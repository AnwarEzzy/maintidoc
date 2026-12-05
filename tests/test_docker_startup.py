import io
import json
import unittest
from unittest.mock import patch

from docker.start_app import main


MODELS = ["qwen3:4b-instruct-2507-q4_K_M", "qwen3-vl:2b-instruct-q4_K_M"]


def healthy_response():
    response = io.BytesIO(b"ok")
    response.status = 200
    return response


class DockerStartupTests(unittest.TestCase):
    @patch("docker.start_app.os.execv")
    @patch("docker.start_app.read_json", return_value={"models": [{"name": name} for name in MODELS]})
    @patch("docker.start_app.urlopen", return_value=None)
    @patch("docker.start_app.database")
    def test_existing_models_start_streamlit_without_download(self, database, urlopen, _, execute):
        urlopen.return_value = healthy_response()
        main()
        self.assertEqual(urlopen.call_count, 1)
        arguments = execute.call_args.args[1]
        self.assertIn("--server.address=0.0.0.0", arguments)
        self.assertIn("--server.port=8501", arguments)
        database.return_value.__enter__.return_value.exec_driver_sql.assert_called_once_with("SELECT 1")

    @patch("docker.start_app.os.execv")
    @patch("docker.start_app.read_json", return_value={"models": [{"name": MODELS[0]}]})
    @patch("docker.start_app.urlopen")
    @patch("docker.start_app.database")
    def test_only_missing_model_is_downloaded(self, _, urlopen, __, execute):
        urlopen.side_effect = [healthy_response(), io.BytesIO(b'{"status":"success"}')]
        main()
        request = urlopen.call_args.args[0]
        self.assertEqual(json.loads(request.data)["model"], MODELS[1])
        self.assertEqual(request.method, "POST")
        execute.assert_called_once()

    @patch("docker.start_app.os.execv")
    @patch("docker.start_app.time.monotonic", side_effect=[0, 901])
    @patch("docker.start_app.database")
    def test_unavailable_services_do_not_launch_application(self, database, _, execute):
        database.return_value.__enter__.side_effect = ConnectionError("offline")
        with self.assertRaisesRegex(RuntimeError, "15 minutes"):
            main()
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
