"""The client for web browsers, run by Node.js: it writes and reads the bytes of the Python package."""

import json
import shutil
import subprocess
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from ckksml_engine import ckks

WEB = resources.files("ckksml_engine") / "web"
pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not (WEB / "ckksml_engine_wasm_bg.wasm").is_file(),
    reason="needs Node.js and the files of ci/build_web.sh",
)


def test_a_page_and_python_share_keys_and_ciphertexts(tmp_path):
    shape = (1 << 12, 3, 40, 60, 2, 50)
    context = ckks.Context(*shape, None)
    secret = context.secret_key()
    x, y = [0.5, -2.0, 3.25, 0.0, 1.0], [4.0, 0.25, -1.0, 2.0, -0.5]
    (tmp_path / "secret.bin").write_bytes(secret.to_bytes())
    (tmp_path / "theirs.bin").write_bytes(context.encrypt(secret, np.array(y)).to_bytes())
    script = Path(__file__).with_name("web_client.mjs")
    command = ["node", str(script), str(WEB), str(tmp_path), json.dumps([*shape, 0]), json.dumps(x)]
    run = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    np.testing.assert_allclose(result["values"], y, atol=1e-6)

    keys = context.load_evaluation_keys((tmp_path / "keys.bin").read_bytes())
    ours = context.load_ciphertext((tmp_path / "ours.bin").read_bytes())
    rotated = context.rotate(keys, context.sum_of_products(keys, [(ours, ours)]), 1)
    np.testing.assert_allclose(context.decrypt(secret, rotated)[:4], np.square(x)[1:], atol=1e-6)

    assert [m.split()[0] for m in result["refused"]] == ["the", "these", "these"]
    assert bytes(result["fresh"]) != secret.to_bytes() and len(result["fresh"]) == len(secret.to_bytes())
