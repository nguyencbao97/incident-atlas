"""Exercise the published assets on a local server with the network disabled after load."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from playwright.sync_api import sync_playwright


def smoke(page, url):
    errors, requests = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: requests.append(request.url))
    page.goto(url)
    assert not errors, errors
    assert all(target.startswith(url) for target in requests), requests
    page.context.set_offline(True)
    initial = len(requests)
    item = page.locator
    assert item("#route").inner_text() == "Identity"
    assert item(".bar").count() == item(".slider").count() == 5
    assert item(".effect").count() > 0
    assert item(".case").count() == 3
    item(".case summary").first.click()
    assert item(".case p").first.is_visible()
    item("#explain").click()
    assert "Candidate set" in item("#policy").inner_text()
    for width in (320, 390, 768, 820, 1024, 1440):
        page.set_viewport_size({"width": width, "height": 915})
        for tab in ("resultsTab", "labTab"):
            item("#" + tab).click()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (width, tab)
    for i, team in enumerate(("Identity", "Messaging", "Endpoint", "Collaboration", "Network", "Human review")):
        item("#scenario").select_option(str(i))
        assert item("#route").inner_text() == team
    item("#scenario").select_option("3")
    item("#normal").click()
    assert item("#route").inner_text() == "Human review"
    item("#reset").click()
    assert item("#route").inner_text() == "Collaboration"
    item("#metric3").press("Home")
    assert item("output").nth(3).inner_text() == "0.0%"
    item("#text").fill("zzzzzz")
    assert item("#route").inner_text() == "Human review"
    assert item(".case").count() == 0
    item("#resultsTab").click()
    assert "292 / 300" in item("#summary").inner_text()
    assert "77.7%" in item("#quality").inner_text()
    assert item("#confusion tbody td").count() == 25
    assert item("#benchmark tbody tr").count() == 4
    item("#labTab").click()
    assert item("#text").input_value() == "zzzzzz"
    assert not errors, errors
    assert initial == len(requests), requests[initial:]


if __name__ == "__main__":
    handler = partial(SimpleHTTPRequestHandler, directory="docs")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(channel="chrome")
        try:
            smoke(browser.new_page(), f"http://127.0.0.1:{server.server_port}/")
        finally:
            browser.close()
            server.shutdown()
