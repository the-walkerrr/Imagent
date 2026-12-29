"""Shared helpers: every test runs against its own temporary Imagent folder, never the real one."""

import contextlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from imagent import config
from imagent.db.connection import init_db
from imagent.os_specific import power, scheduler
from imagent.image_processing.hashing import compute_hash, compute_pixel_hash
from imagent.image_processing.metadata import extract_file_metadata, iso_utc


# The zip of test pictures that setup downloads (config.TEST_PICTURES_URL): tests unpack this copy and never go online.
SAMPLE_ZIP = Path(__file__).resolve().parent / "data" / "images.zip"

# What setup measured about a computer (db/operations.set_device_settings).
DEVICE = {"num_ctx": 8192, "use_mmap": False, "image_long_edge": 1024, "timeout_seconds": 300, "one_model_at_a_time": False, "measurements": {}}


class IsolatedHome(unittest.TestCase):
    """A test case whose database, config.json and lock files live in a temporary folder."""

    def setUp(self):
        # A run puts the measured settings in place of config's starting values (config.apply_device_settings); undo that afterwards.
        for name in ("OLLAMA_TIMEOUT", "OLLAMA_NUM_CTX", "OLLAMA_USE_MMAP", "IMAGE_MAX_LONG_EDGE", "ONE_MODEL_AT_A_TIME"):
            patcher = mock.patch.object(config, name, getattr(config, name))
            patcher.start()
            self.addCleanup(patcher.stop)
        for options in (config.LLM_OPTIONS, config.EMBED_OPTIONS):
            patcher = mock.patch.dict(options)
            patcher.start()
            self.addCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name) / "imagent-home"
        self.work = Path(tmp.name) / "work"
        self.work.mkdir()
        self.tools = Path(tmp.name) / "imagent-tools"
        for name, value in (("IMAGENT_HOME", self.home), ("DB_PATH", self.home / "imagent.db"),
                            ("CONFIG_PATH", self.home / "config.json"), ("TOOLS_DIR", self.tools),
                            ("OLLAMA_DIR", self.tools / "ollama")):
            patcher = mock.patch.object(config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        # Never the real scheduler, a real window or this computer's battery: whatever a test does ends here.
        self.jobs = Path(tmp.name) / "LaunchAgents"
        for target, name, value in ((scheduler, "_job_file", lambda: self.jobs / f"{scheduler.LABEL}.plist"),
                                    (scheduler, "_run", mock.Mock(return_value=subprocess.CompletedProcess((), 0, "", ""))),
                                    (power, "_pmset", mock.Mock(return_value="")), (power, "keep_awake", contextlib.nullcontext)):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def connect(self):
        conn = init_db(str(config.DB_PATH))
        self.addCleanup(conn.close)
        return conn

    def make_image(self, path: Path, shade: int = 0) -> Path:
        """Write a small valid image; a different ``shade`` gives different content (and so a different hash)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (shade % 256, (shade // 256) % 256, 7)).save(path)
        return path


def add_indexed(conn, root_id: int, path: Path) -> None:
    """Record ``path`` as indexed, the way a finished index run leaves it (no model involved): its hashes and facts about the file."""
    details = extract_file_metadata(str(path))
    with conn:
        conn.execute(
            """INSERT INTO image_data(root_id, file_path, hash, pixel_hash, vlm_metadata_json, modified_at,
                   width, height, file_size, taken_at, camera_make, camera_model, gps_lat, gps_lon)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (root_id, str(path), compute_hash(str(path)), compute_pixel_hash(str(path)), "{}", iso_utc(os.stat(path).st_mtime),
             details["width"], details["height"], details["file_size"], details["taken_at"], details["camera_make"],
             details["camera_model"], details["gps_lat"], details["gps_lon"]),
        )


SETTINGS = {"vlm_model": "v:latest", "embedding_model": "e:latest", "judge_model": "j:latest",
            "vlm_digest": "vd", "embedding_digest": "ed", "judge_digest": "jd", "embedding_dim": 3}


def models(**digests):
    return SimpleNamespace(models=[SimpleNamespace(model=name, digest=digest) for name, digest in digests.items()])


class ReadyClient:
    """A stand-in client that lists the given models and says what the vision model can do."""

    def __init__(self, listing, capabilities=("completion", "vision")):
        self.listing, self.capabilities, self.copied = listing, list(capabilities), []

    def list(self):
        return self.listing

    def show(self, name):
        return SimpleNamespace(capabilities=self.capabilities)

    def copy(self, source, destination):
        self.copied.append((source, destination))
        self.listing.models.append(SimpleNamespace(model=destination, digest=next(m.digest for m in self.listing.models if m.model == source)))

