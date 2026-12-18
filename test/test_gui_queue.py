import threading
from urllib.parse import quote

from paper_agent.gui import PaperQueue, _gradio_file_url, get_config_or_env
from paper_agent.schemas.qa import SummaryRunResult


def test_queue_enqueue_validates_and_deduplicates():
    controller = PaperQueue()

    accepted, rejected = controller.enqueue(
        "https://example.org/2601.00001.pdf\nnot-a-url\nhttps://example.org/2601.00001.pdf"
    )

    assert accepted == ["https://example.org/2601.00001.pdf"]
    assert len(rejected) == 2
    assert "已在队列中" in rejected[1]


def test_queue_downloads_overlap_with_summary_and_reports_both_outcomes(tmp_path):
    controller = PaperQueue(download_workers=2, summary_workers=1)
    summary_started = threading.Event()
    second_download_started = threading.Event()
    release_summary = threading.Event()

    def downloader(item, options):
        if str(item["url"]).endswith("2.pdf"):
            assert summary_started.wait(5)
            second_download_started.set()
        return tmp_path / f"{item['name']}.pdf"

    def summarizer(item, options):
        if str(item["url"]).endswith("1.pdf"):
            summary_started.set()
            assert release_summary.wait(5)
            docx = tmp_path / "result.docx"
            docx.write_bytes(b"docx")
            return SummaryRunResult(
                status="success", message="ok", downloadable=True, docx_path=docx
            )
        return SummaryRunResult(status="failed", message="boom", downloadable=False)

    controller.downloader = downloader
    controller.summarizer = summarizer
    controller.enqueue(
        [
            "https://example.org/2601.00001.pdf",
            "https://example.org/2601.00002.pdf",
        ]
    )

    assert controller.start({})
    assert second_download_started.wait(5)
    assert not controller.wait(0.1)

    release_summary.set()
    assert controller.wait(10)

    rendered = controller.render()
    assert "生成成功（1）" in rendered
    assert "生成失败（1）" in rendered
    assert "boom" in rendered
    assert controller.success_files() == [str(tmp_path / "result.docx")]


def test_queue_stop_marks_pending_items_cancelled(tmp_path):
    controller = PaperQueue(download_workers=1, summary_workers=1)
    release_download = threading.Event()

    def downloader(item, options):
        assert release_download.wait(5)
        return tmp_path / f"{item['name']}.pdf"

    controller.downloader = downloader
    controller.enqueue(
        [
            "https://example.org/2601.00001.pdf",
            "https://example.org/2601.00002.pdf",
        ]
    )
    assert controller.start({})

    controller.stop()
    release_download.set()
    assert controller.wait(10)

    statuses = {item["status"] for item in controller.items}
    assert statuses == {"cancelled"}
    assert "已停止（2）" in controller.render()


def test_queue_picks_up_link_added_while_running(tmp_path):
    controller = PaperQueue(download_workers=1, summary_workers=1)
    first_download_started = threading.Event()
    second_download_started = threading.Event()
    release_first_download = threading.Event()

    def downloader(item, options):
        if str(item["url"]).endswith("1.pdf"):
            first_download_started.set()
            assert release_first_download.wait(5)
        else:
            second_download_started.set()
        return tmp_path / f"{item['name']}.pdf"

    def summarizer(item, options):
        docx = tmp_path / f"{item['name']}.docx"
        docx.write_bytes(b"docx")
        return SummaryRunResult(
            status="success", message="ok", downloadable=True, docx_path=docx
        )

    controller.downloader = downloader
    controller.summarizer = summarizer
    controller.enqueue(["https://example.org/2601.00001.pdf"])
    assert controller.start({})
    assert first_download_started.wait(5)

    controller.enqueue(["https://example.org/2601.00002.pdf"])
    assert controller.start({})
    release_first_download.set()

    assert second_download_started.wait(5)
    assert controller.wait(10)
    statuses = {item["status"] for item in controller.items}
    assert statuses == {"success"}


def test_queue_publishes_finished_result_for_original_preview_view(tmp_path):
    controller = PaperQueue(download_workers=1, summary_workers=1)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"pdf")
    docx = tmp_path / "paper.docx"
    docx.write_bytes(b"docx")

    def downloader(item, options):
        return pdf

    def summarizer(item, options):
        return SummaryRunResult(
            status="success", message="ok", downloadable=True, docx_path=docx
        )

    controller.downloader = downloader
    controller.summarizer = summarizer
    controller.enqueue(["https://example.org/2601.00003.pdf"])
    assert controller.start({})
    assert controller.wait(10)

    finished = controller.take_result()
    assert finished["result"].docx_path == docx
    assert finished["pdf"] == str(pdf)
    assert controller.take_result() is None


def test_queue_refresh_keeps_result_view_unchanged_without_finished_result():
    import gradio as gr

    from paper_agent.gui import _paper_queue_for, queue_refresh

    session = "preview-state-test"
    updates = queue_refresh(session, {"session_id": None})

    assert len(updates) == 7
    assert all(update == gr.update() for update in updates[:6])
    assert "队列状态" in updates[6]["value"]
    assert _paper_queue_for(session).take_result() is None

    repeated_updates = queue_refresh(session, {"session_id": None})
    assert repeated_updates[6] == gr.update()

    active_updates = queue_refresh(session, {"session_id": "active"})
    assert all(update == gr.update() for update in active_updates[:6])
    assert active_updates[6] == gr.update()


def test_gui_uses_project_config_for_codex_url():
    assert get_config_or_env("CODEX_BASE_URL")


def test_submit_duplicate_active_link_is_ignored_without_error(monkeypatch):
    from paper_agent import gui

    active_url = "https://example.org/2601.00001.pdf"

    class FakeQueue:
        def has_active(self, url):
            return url == active_url

        def enqueue(self, urls):
            raise AssertionError("active duplicate should not be enqueued again")

        def start(self, options):
            raise AssertionError("active duplicate should not restart the queue")

    monkeypatch.setattr(gui, "_paper_queue_for", lambda session: FakeQueue())

    updates = gui._submit_links_to_queue(
        active_url, "All", "", 13, "", "duplicate-session"
    )

    assert len(updates) == 6


def test_queue_render_links_each_successful_docx_for_download(tmp_path):
    pdf = tmp_path / "2607.03795.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    docx = tmp_path / "2607.03795-summary.docx"
    docx.write_bytes(b"docx")

    controller = PaperQueue()
    controller.items.append(
        {
            "id": "item-1",
            "url": "https://arxiv.org/pdf/2607.03795",
            "name": "01-2607.03795",
            "status": "success",
            "detail": "生成成功",
            "pdf": str(pdf),
            "docx": str(docx),
        }
    )

    rendered = controller.render()

    docx_url = _gradio_file_url(docx)
    pdf_url = _gradio_file_url(pdf)
    assert docx_url == f"/gradio_api/file={quote(docx.resolve().as_posix(), safe='/:')}"
    assert f"[下载 Word]({docx_url})" in rendered
    assert f"[预览 PDF]({pdf_url})" in rendered
    assert f"[01-2607.03795]({docx_url})" in rendered
