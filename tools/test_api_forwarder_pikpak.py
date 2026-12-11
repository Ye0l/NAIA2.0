"""api_forwarder sample extension: the PikPak upload mode, against a fake PikPak server.

Runs in the existing tools/test_*.py CI discovery. No network and no PikPak account: ``requests`` is
replaced by an in-process fake that answers the same endpoints the PikPak web client uses (captcha init,
sign-in, token refresh, folder list/create, file create, OSS PUT). It checks the request shapes the
extension sends, token reuse across uploads, folder creation and caching, instant upload, the sidecar,
and that the other payload modes still require an endpoint URL.
"""
import base64
import hashlib
import hmac
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "release_assets" / "samples" / "extensions" / "api_forwarder" / "main.py"


def load_extension():
    spec = importlib.util.spec_from_file_location("api_forwarder_under_test", MAIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakePikPak:
    """Just enough of PikPak's API to drive the extension end to end."""

    BUCKET = "vip-lixian-07"
    SECRET = "sts-secret"

    def __init__(self):
        self.calls = []
        self.folders = {}  # (parent_id, name) -> id
        self.files = []
        self.objects = {}
        self.known_gcids = set()
        self.signins = 0
        self.refreshes = 0
        self.expire_next_drive_call = False
        self.captcha_url = ""

    # requests.request / requests.put entry points
    def request(self, method, url, params=None, json=None, headers=None, **_):
        return self._dispatch(method, url, params or {}, json, headers or {}, None)

    def put(self, url, data=None, headers=None, **_):
        return self._dispatch("PUT", url, {}, None, headers or {}, data)

    def _dispatch(self, method, url, params, body, headers, data):
        parsed = urlparse(url)
        self.calls.append((method, parsed.netloc, parsed.path, params, body, headers))
        host, path = parsed.netloc, parsed.path
        if host == "user.mypikpak.com" and path == "/v1/shield/captcha/init":
            assert body["client_id"] and body["device_id"] and body["action"]
            if self.captcha_url:
                return FakeResponse(200, {"url": self.captcha_url})
            return FakeResponse(200, {"captcha_token": f"ck-{len(self.calls)}", "expires_in": 300})
        if (host == "user.mypikpak.com" and path in ("/v1/auth/signin", "/v1/auth/token")
                and body and body.get("client_secret")
                and (headers.get("User-Agent") or headers.get("Referer") or headers.get("Origin"))):
            # PikPak refuses a client_secret sent with browser headers.
            return FakeResponse(403, {"error": "[Danger], Please Do Not Save Your client_secret in browser,"
                                               " it is NOT SAFE", "error_code": 4002})
        if host == "user.mypikpak.com" and path == "/v1/auth/signin":
            self.signins += 1
            assert body["captcha_token"].startswith("ck-")
            if body["password"] != "pw":
                return FakeResponse(400, {"error": "invalid_account_or_password", "error_code": 4022})
            return FakeResponse(200, {"access_token": "at-1", "refresh_token": "rt-1",
                                      "expires_in": 7200, "sub": "user-1"})
        if host == "user.mypikpak.com" and path == "/v1/auth/token":
            self.refreshes += 1
            if body["refresh_token"] not in ("rt-1", "seed-rt"):
                return FakeResponse(400, {"error": "invalid_grant", "error_code": 4126})
            return FakeResponse(200, {"access_token": f"at-r{self.refreshes}", "refresh_token": "rt-1",
                                      "expires_in": 7200, "sub": "user-1"})
        if host == "api-drive.mypikpak.com":
            assert headers["Authorization"].startswith("Bearer at-"), headers
            assert headers["X-Captcha-Token"].startswith("ck-")
            assert headers["X-Device-Id"]
            if self.expire_next_drive_call:
                self.expire_next_drive_call = False
                return FakeResponse(401, {"error": "unauthenticated", "error_code": 16})
            if method == "GET" and path == "/drive/v1/files":
                parent = params.get("parent_id", "")
                filters = json_loads(params["filters"])
                assert filters["kind"] == {"eq": "drive#folder"}
                files = [{"id": fid, "name": name, "kind": "drive#folder"}
                         for (pid, name), fid in self.folders.items() if pid == parent]
                return FakeResponse(200, {"files": files, "next_page_token": ""})
            if method == "POST" and path == "/drive/v1/files":
                if body["kind"] == "drive#folder":
                    fid = f"fold-{len(self.folders) + 1}"
                    self.folders[(body["parent_id"], body["name"])] = fid
                    return FakeResponse(200, {"file": {"id": fid, "name": body["name"], "kind": "drive#folder"}})
                assert body["upload_type"] == "UPLOAD_TYPE_RESUMABLE"
                self.files.append(body)
                if body["hash"] in self.known_gcids:
                    return FakeResponse(200, {"file": {"id": "f", "name": body["name"],
                                                       "phase": "PHASE_TYPE_COMPLETE"}})
                self.known_gcids.add(body["hash"])
                key = f"key/{len(self.files)}"
                return FakeResponse(200, {
                    "upload_type": "UPLOAD_TYPE_RESUMABLE",
                    "file": {"id": "f", "name": body["name"], "phase": "PHASE_TYPE_PENDING"},
                    "resumable": {"provider": "PROVIDER_ALIYUN", "params": {
                        "access_key_id": "AK", "access_key_secret": self.SECRET,
                        "bucket": self.BUCKET, "endpoint": "upload-a10b.mypikpak.net",
                        "key": key, "security_token": "STS",
                    }},
                })
        if method == "PUT" and host == f"{self.BUCKET}.mypikpak.com":
            key = path.lstrip("/")
            expected = "PUT\n\n{ct}\n{date}\nx-oss-security-token:STS\n/{bucket}/{key}".format(
                ct=headers["Content-Type"], date=headers["Date"], bucket=self.BUCKET, key=key)
            sig = base64.b64encode(hmac.new(self.SECRET.encode(), expected.encode(), hashlib.sha1).digest())
            if headers["Authorization"] != f"OSS AK:{sig.decode()}":
                return FakeResponse(403, None, "SignatureDoesNotMatch")
            self.objects[key] = data
            return FakeResponse(200, None, "")
        return FakeResponse(404, {"error": "not_found", "error_code": 404})


def json_loads(text):
    return json.loads(text)


class FakeCtx:
    def __init__(self, ext_dir, settings):
        self.ext_dir = Path(ext_dir)
        self.settings = settings
        self.logs = []
        self.toasts = []

    def log(self, message):
        self.logs.append(message)

    def show_toast(self, message, level="info"):
        self.toasts.append((level, message))

    def load_settings(self, defaults):
        merged = dict(defaults)
        merged.update(self.settings)
        return merged

    def get_api_mode(self):
        return "nai"


class PikPakModeContract(unittest.TestCase):
    def setUp(self):
        self.ext = load_extension()
        self.server = FakePikPak()
        fake_requests = types.SimpleNamespace(
            request=self.server.request, put=self.server.put, RequestException=OSError,
        )
        patcher = patch.dict(sys.modules, {"requests": fake_requests})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.temp = tempfile.TemporaryDirectory(prefix="naia-pikpak-test-")
        self.addCleanup(self.temp.cleanup)
        self.settings = {
            "payload_mode": "pikpak", "endpoint_url": "", "pikpak_username": "me@example.com",
            "pikpak_password": "pw", "pikpak_dir": "NAIA/{date}", "image_format": "png",
            "include_metadata": True, "retries": 0,
        }
        self.ctx = FakeCtx(self.temp.name, self.settings)
        self.forwarder = self.ext.ApiForwarder(self.ctx)

    def job(self, color=(10, 20, 30)):
        from PIL import Image

        image = Image.new("RGB", (8, 8), color)
        image.info = {"Software": "NAIA", "Comment": json.dumps({"seed": 7})}
        return {"info": {"request_id": f"req-{color[0]}"}, "image": image, "file_path": "", "settings": dict(
            self.ext.DEFAULT_SETTINGS, **self.settings)}

    def test_gcid_and_sign_are_stable(self):
        # gcid of empty data is sha1 of nothing; a small file is sha1(sha1(block)).
        self.assertEqual(self.ext._pikpak_gcid(b""), hashlib.sha1().hexdigest())
        inner = hashlib.sha1(b"abc").digest()
        self.assertEqual(self.ext._pikpak_gcid(b"abc"), hashlib.sha1(inner).hexdigest())
        sign = self.ext._pikpak_captcha_sign("d" * 32, "1700000000000")
        self.assertTrue(sign.startswith("1.") and len(sign) == 34)
        self.assertEqual(sign, self.ext._pikpak_captcha_sign("d" * 32, "1700000000000"))

    def test_upload_endpoint_normalization(self):
        url = self.ext._pikpak_upload_url
        for endpoint in ("mypikpak.com", "mypikpak.net", "upload-a10b.mypikpak.com",
                         "vip-lixian-07.mypikpak.net", "https://upload-a10b.mypikpak.net"):
            self.assertEqual(url(endpoint, "vip-lixian-07", "a/b c"),
                             "https://vip-lixian-07.mypikpak.com/a/b%20c")
        self.assertEqual(url("oss-ap-southeast-1.aliyuncs.com", "bk", "k"),
                         "https://bk.oss-ap-southeast-1.aliyuncs.com/k")

    def test_upload_logs_in_once_and_reuses_folders(self):
        self.forwarder._deliver(self.job((10, 20, 30)))
        self.forwarder._deliver(self.job((40, 50, 60)))
        self.assertEqual(self.server.signins, 1)
        self.assertEqual(len(self.server.objects), 2)
        # NAIA and the date folder were created once each and then served from the cache.
        self.assertEqual(len(self.server.folders), 2)
        folder_lists = [c for c in self.server.calls if c[0] == "GET" and c[2] == "/drive/v1/files"]
        self.assertEqual(len(folder_lists), 2)
        self.assertTrue(any("이미지 API 전송 완료" in line for line in self.ctx.logs), self.ctx.logs)
        session = json.loads((Path(self.temp.name) / "pikpak_session.json").read_text(encoding="utf-8"))
        self.assertEqual(session["refresh_token"], "rt-1")
        self.assertNotIn("pw", json.dumps(session))

        # A new extension instance reuses the stored token instead of signing in again.
        again = self.ext.ApiForwarder(self.ctx)
        again._deliver(self.job((70, 80, 90)))
        self.assertEqual(self.server.signins, 1)

    def test_instant_upload_and_sidecar(self):
        self.settings["webdav_sidecar"] = True
        self.forwarder._deliver(self.job())
        uploaded = len(self.server.objects)
        self.assertEqual(uploaded, 2)  # image + .json sidecar
        self.assertTrue(any(name.endswith(".json") for name in (f["name"] for f in self.server.files)))
        self.server.files.clear()
        self.forwarder._deliver(self.job())  # same pixels, same request id → same content
        self.assertEqual(len(self.server.objects), uploaded)
        self.assertTrue(any("즉시 업로드" in line for line in self.ctx.logs))

    def test_expired_access_token_is_refreshed_once(self):
        self.forwarder._deliver(self.job())
        self.server.expire_next_drive_call = True
        self.forwarder._deliver(self.job((1, 2, 3)))
        self.assertEqual(self.server.refreshes, 1)
        self.assertEqual(self.server.signins, 1)
        self.assertEqual(len(self.server.objects), 2)

    def test_refresh_token_without_password(self):
        self.settings.update({"pikpak_username": "", "pikpak_password": "", "pikpak_refresh_token": "seed-rt"})
        self.forwarder._deliver(self.job())
        self.assertEqual(self.server.signins, 0)
        self.assertEqual(self.server.refreshes, 1)
        self.assertEqual(len(self.server.objects), 1)

    def test_pasted_refresh_token_is_cleaned(self):
        clean = self.ext._pikpak_clean_refresh_token
        self.assertEqual(clean('  "os.abc"  '), "os.abc")
        self.assertEqual(clean("'os.abc'"), "os.abc")
        self.assertEqual(clean('{"access_token": "at", "refresh_token": "os.abc", "expires_in": 7200}'),
                         "os.abc")
        self.assertEqual(clean(""), "")
        self.assertEqual(clean(None), "")
        # The whole credentials JSON pasted from the browser still logs in by refresh.
        self.settings.update({"pikpak_username": "", "pikpak_password": "",
                              "pikpak_refresh_token": '{"refresh_token": "seed-rt"}'})
        self.forwarder._deliver(self.job())
        self.assertEqual(self.server.refreshes, 1)
        self.assertEqual(len(self.server.objects), 1)

    def test_missing_auth_says_which_fields_were_read(self):
        message = self.ext._pikpak_missing_auth_message
        empty = message("", "", "")
        self.assertIn("refresh token 비어 있음", empty)
        only_user = message("me@gmail.com", "", "")
        self.assertIn("아이디 있음", only_user)
        self.assertIn("아이디를 비우고", only_user)
        self.assertNotIn("me@gmail.com", only_user)

    def test_rejected_refresh_token_is_reported_every_time(self):
        # A refresh token the server rejects must not turn into "no login configured" on the
        # following sends (it used to: the token was dropped but marked as already applied).
        self.settings.update({"pikpak_username": "", "pikpak_password": "", "pikpak_refresh_token": "bad-rt"})
        for _ in range(3):
            self.forwarder._deliver(self.job())
        failures = [line for line in self.ctx.logs if "이미지 API 전송 실패" in line]
        self.assertEqual(len(failures), 3, self.ctx.logs)
        for line in failures:
            self.assertIn("refresh token 으로 로그인하지 못했습니다", line)
            self.assertNotIn("인증 정보가 없습니다", line)
            self.assertNotIn("bad-rt", line)
        self.assertEqual(self.server.refreshes, 3)

        # A fresh token pasted afterwards is used straight away.
        self.settings["pikpak_refresh_token"] = "seed-rt"
        self.forwarder._deliver(self.job((5, 6, 7)))
        self.assertEqual(len(self.server.objects), 1)

    def test_session_left_by_older_version_retries_the_configured_token(self):
        # Older builds saved a session with the token's fingerprint but no refresh token after
        # a failed refresh. The configured token must be tried again instead of being ignored.
        import hashlib

        fingerprint = hashlib.sha256(b"seed-rt").hexdigest()[:16]
        session = {"account": "(refresh token)", "seed_fingerprint": fingerprint, "device_id": "d" * 32}
        (Path(self.temp.name) / "pikpak_session.json").write_text(json.dumps(session), encoding="utf-8")
        self.settings.update({"pikpak_username": "", "pikpak_password": "", "pikpak_refresh_token": "seed-rt"})
        forwarder = self.ext.ApiForwarder(self.ctx)
        forwarder._deliver(self.job())
        self.assertEqual(self.server.refreshes, 1)
        self.assertEqual(len(self.server.objects), 1)

    def test_auth_requests_carry_no_browser_headers(self):
        self.forwarder._deliver(self.job())
        self.settings.update({"pikpak_username": "", "pikpak_password": "", "pikpak_refresh_token": "seed-rt"})
        self.ext.ApiForwarder(self.ctx)._deliver(self.job((9, 9, 9)))
        auth = [c for c in self.server.calls if c[2] in ("/v1/auth/signin", "/v1/auth/token")]
        self.assertEqual({c[2] for c in auth}, {"/v1/auth/signin", "/v1/auth/token"})
        for _, _, _, _, body, headers in auth:
            self.assertTrue(body["client_secret"])
            for name in ("User-Agent", "Referer", "X-Client-Id", "X-Client-Version", "X-Device-Id"):
                self.assertIsNone(headers.get(name), name)
        # Drive calls still look like the web client.
        drive = [c for c in self.server.calls if c[1] == "api-drive.mypikpak.com"]
        self.assertTrue(drive and all(c[5].get("User-Agent") for c in drive))
        self.assertEqual(len(self.server.objects), 2)

    def test_failures_are_reported_not_raised(self):
        self.settings["pikpak_password"] = "wrong"
        self.forwarder._deliver(self.job())
        self.assertTrue(any("이미지 API 전송 실패" in m for _, m in self.ctx.toasts), self.ctx.toasts)
        self.assertNotIn("wrong", " ".join(self.ctx.logs))

        self.settings.update({"pikpak_username": "", "pikpak_password": ""})
        self.forwarder._deliver(self.job())
        self.assertTrue(any("인증 정보가 없습니다" in line for line in self.ctx.logs))

    def test_human_check_is_explained(self):
        self.server.captcha_url = "https://example.invalid/verify"
        self.forwarder._deliver(self.job())
        self.assertTrue(any("사람 확인" in line for line in self.ctx.logs))
        self.assertEqual(self.server.objects, {})

    def test_endpoint_only_required_outside_pikpak(self):
        self.assertFalse(self.ext._needs_endpoint({"payload_mode": "pikpak"}))
        for mode in ("multipart", "json", "webdav"):
            self.assertTrue(self.ext._needs_endpoint({"payload_mode": mode}))
        self.assertIn("pikpak", self.ext.PAYLOAD_MODES)


if __name__ == "__main__":
    unittest.main()
