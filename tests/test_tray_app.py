"""A declined cache deletion preserves the actual WAV."""
from PySide6.QtWidgets import QApplication, QMessageBox

import config
import tray_app
from background.jobs import JobStatus
from background.service import BackgroundService
from paths import job_paths, source_fingerprint


def test_declining_cache_deletion_keeps_files(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    service = BackgroundService(lambda _event, _payload: None)
    source = tmp_path / "recording.m4a"
    source.write_bytes(b"recording")
    job_id = service.store.create_if_new(source)["job_id"]
    service.store.start(job_id)
    service.store.finish(job_id, JobStatus.COMPLETED, "Done")
    wav = job_paths(source, config.TRANSCRIPT_DIR, source_fingerprint(source)).wav
    wav.parent.mkdir(parents=True)
    wav.write_bytes(b"cached audio")
    tray = tray_app.TrayApp(qt, service=service)
    tray._fill_menu()
    clear = next(action for action in tray.menu.actions() if action.text() == "清理音频缓存…")

    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.No)
    clear.trigger()
    assert wav.read_bytes() == b"cached audio"

    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    clear.trigger()
    assert not wav.exists()
    assert source.read_bytes() == b"recording"
