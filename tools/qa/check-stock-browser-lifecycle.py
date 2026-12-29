"""Small local smoke: one fresh Chromium per batch, including a failed run.

No model assets, network, or extra installation. Requires existing Chromium
and websocket-client. Run on Linux where /proc can see the browser processes.
"""
import argparse
import json
from pathlib import Path
import tempfile

from stock_browser import StockBrowser


class DeliberateFailure(Exception):
    pass


def check(executable, evidence_dir=None):
    receipts = {}
    parent = Path(evidence_dir) if evidence_dir else Path(__file__).resolve().parents[2]/'dist'/'qa'
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.stock-lifecycle-fixture-', dir=parent) as fixture:
        source = Path(fixture)/'small.html'
        source.write_text('<!doctype html><meta charset="utf-8"><title>local</title><p id="ready">ok</p>')
        for failed in (False, True):
            browser = StockBrowser(executable)
            try:
                with browser:
                    url = browser.stage_html(source).as_uri()
                    # Two contexts sequentially in the *same* browser batch.
                    for turn in range(2):
                        with browser.context() as context:
                            page = context.page()
                            page.goto(url)
                            page.wait_for('document.querySelector("#ready")?.textContent === "ok"', timeout=15)
                            assert page.evaluate('1+1') == 2
                            if failed and turn == 1:
                                raise DeliberateFailure('expected exception after actual page load')
            except DeliberateFailure as error:
                assert failed and not getattr(error, '__notes__', []), error
            else:
                assert not failed, 'Deliberate failure did not occur'
            receipt = browser.cleanup_receipt
            assert receipt['owned_process_count'] > 0 and receipt['profile_anchors'] > 0 and receipt['ownership_complete'], 'Need complete Linux host-visible process evidence'
            assert (not receipt['remaining_owned_pids'] and receipt['endpoint_closed']
                    and receipt['scratch_removed'] and not receipt['cleanup_errors'])
            assert not browser.directory.exists()
            receipts['intentional_failure' if failed else 'success'] = receipt
        # A launcher that exits before DevTools is observable. No browser
        # should be presumed owned: stderr and exact failure receipt survive,
        # uncertainty fails closed and no public output can be announced.
        broken = Path(fixture)/'pre-ready-failure.sh'
        broken.write_text('#!/bin/sh\nprintf "expected startup stderr\\n" >&2\nexit 7\n')
        broken.chmod(0o700)
        incomplete = StockBrowser(str(broken), startup_timeout=2, evidence_dir=evidence_dir or fixture)
        try:
            with incomplete:
                raise AssertionError('Broken launcher unexpectedly became ready')
        except RuntimeError:
            pass
        else:
            raise AssertionError('Pre-ready failure was not reported')
        early = incomplete.cleanup_receipt
        assert early['startup_error'] and not early['ownership_complete']
        assert not early['remaining_owned_pids'] and early['endpoint_closed'] and early['launcher_exit'] == 7
        assert not early['scratch_removed'], 'Unproven owner scratch must survive'
        evidence = Path(early['startup_failure_directory'])
        assert (evidence/'chromium-startup.log').read_text() == 'expected startup stderr\n'
        assert json.loads((evidence/'startup-failure.json').read_text())['startup_error'] == early['startup_error']
        # Exact fixture executable never starts a browser; after subprocess
        # exit and saved evidence, remove only that known test scratch.
        import shutil
        shutil.rmtree(incomplete.directory)
        assert not incomplete.directory.exists()
        receipts['pre_ready_failure'] = {**early, 'known_fixture_scratch_removed_after_evidence': True,
                                          'stderr_verified': True}
    return receipts


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chromium', default=None)
    p.add_argument('--evidence-dir', type=Path, default=None)
    a = p.parse_args()
    print(json.dumps(check(a.chromium, a.evidence_dir), indent=2))
