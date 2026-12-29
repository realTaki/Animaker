"""Run-owned, local-only Chromium CDP batch for ordinary stock GLTFLoader QA.

Use one fresh browser/profile for a batch, not the user's browser and not one
Chromium process per frame. Callers keep scientific outputs outside this scratch
directory. Requires an installed Chromium/Chrome and websocket-client; no
download or shared service. Linux /proc checks supplement graceful teardown.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request


class CDPError(RuntimeError):
    pass


class StockBrowser:
    def __init__(self, executable=None, *, startup_timeout=30, cleanup_timeout=15, evidence_dir=None):
        self.executable = executable or next((v for n in ('chromium', 'google-chrome', 'chromium-browser')
                                              if (v := shutil.which(n))), None)
        if not self.executable:
            raise RuntimeError('An existing local Chromium executable is required')
        self.startup_timeout, self.cleanup_timeout = startup_timeout, cleanup_timeout
        self.directory = self.profile = self.proc = self.ws = self.log = self.port = None
        self._id = 0
        self._events = []
        self._contexts = set()
        self._owned = {}
        self._snap_scope = set()
        self.cleanup_receipt = None
        self.evidence_dir = None if evidence_dir is None else Path(evidence_dir).resolve()
        self._session = None
        self._launch_floor = None
        self._profile_anchor = {}
        self._scan_issues = []
        self._ready = False
        self._startup_error = None
        self._failure_artifact = None
        self._group_at_launch = None

    def _http(self, path):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f'http://127.0.0.1:{self.port}/{path}', timeout=2) as response:
            return json.load(response)

    def _connect(self):
        import websocket
        lines = (self.profile/'DevToolsActivePort').read_text().splitlines()
        if len(lines) != 2 or not lines[1].startswith('/devtools/browser/'):
            raise RuntimeError('Invalid run-owned DevTools port file')
        self.port = int(lines[0])
        if not 0 < self.port < 65536:
            raise RuntimeError('Invalid run-owned DevTools port')
        url = self._http('json/version')['webSocketDebuggerUrl']
        u = urllib.parse.urlsplit(url)
        if (u.scheme != 'ws' or u.hostname != '127.0.0.1' or u.port != self.port
                or u.path != lines[1] or u.query or u.fragment):
            raise RuntimeError('DevTools endpoint does not match this fresh profile')
        self.ws = websocket.create_connection(url, timeout=20, suppress_origin=True)

    def __enter__(self):
        # Snap Chromium cannot see every /tmp path. Its normal user-owned area
        # is preferable when present; this path is uniquely ours, never shared.
        parent = Path.home()/'snap/chromium/common'
        if not parent.is_dir():
            parent = Path(__file__).resolve().parents[2]/'dist'
        # One scoped scratch namespace, not a top-level directory per run.
        parent = parent/'animake-stock-qa'
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix='run-', dir=parent)).resolve()
        self.profile = self.directory/'profile'
        if hasattr(self, '_run_owned_intent'): self._run_owned_intent(self.profile)
        self.log = (self.directory/'chromium.log').open('wb')
        try:
            if not Path('/proc/self/stat').is_file():
                raise RuntimeError('Linux host-visible /proc is required for owned Chromium proof')
            self._launch_floor = int(float(Path('/proc/uptime').read_text().split()[0])*os.sysconf('SC_CLK_TCK'))-1
            self.proc = subprocess.Popen([
                self.executable, '--headless', '--no-sandbox', '--disable-dev-shm-usage',
                '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
                '--enable-webgl', '--hide-scrollbars', '--disable-background-networking',
                '--disable-component-update', '--disable-default-apps', '--disable-sync',
                '--no-first-run', '--no-default-browser-check',
                '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=0',
                f'--user-data-dir={self.profile}', 'about:blank'
            ], stdout=self.log, stderr=self.log, start_new_session=True)
            # Session and process-group IDs stay valid when a Snap launcher or
            # renderer reparents. They are set by Popen before the executable.
            self._session = self.proc.pid
            self._group_at_launch = self.proc.pid
            if hasattr(self, '_run_owned_anchor'): self._run_owned_anchor()
            self._remember_owned()
            deadline = time.monotonic()+self.startup_timeout
            while time.monotonic() < deadline:
                if (self.profile/'DevToolsActivePort').is_file():
                    try:
                        self._connect()
                        self._remember_owned()
                        if not self._profile_anchor or self._scan_issues:
                            raise RuntimeError('Could not establish full run-owned Chromium process evidence')
                        self._ready = True
                        return self
                    except (OSError, ValueError, KeyError):
                        pass
                if self.proc.poll() is not None:
                    raise RuntimeError('Run-owned Chromium launcher exited before DevTools startup')
                time.sleep(.1)
            raise TimeoutError('Run-owned Chromium did not become ready')
        except BaseException as error:
            self._startup_error = f'{type(error).__name__}: {error}'
            try:
                self.close()
            except Exception as cleanup:
                error.add_note(f'Browser startup cleanup: {cleanup}')
            raise

    def call(self, method, params=None, *, session_id=None):
        if self.ws is None:
            raise RuntimeError('No run-owned browser connection')
        self._id += 1
        ident = self._id
        msg = dict(id=ident, method=method, params=params or {})
        if session_id:
            msg['sessionId'] = session_id
        self.ws.send(json.dumps(msg))
        while True:
            reply = json.loads(self.ws.recv())
            if reply.get('id') == ident:
                if 'error' in reply:
                    raise CDPError(str(reply['error']))
                return reply.get('result', {})
            if reply.get('method') in ('Runtime.exceptionThrown', 'Network.requestWillBeSent'):
                self._events.append(reply)

    def stage_html(self, source):
        """Copy caller-owned standalone local HTML bytes to this scratch only."""
        destination = self.directory/'fixture.html'
        shutil.copyfile(source, destination)
        return destination

    @contextmanager
    def context(self):
        """Isolated explicit browser context. All its targets are disposed first."""
        ident = self.call('Target.createBrowserContext', {'disposeOnDetach': True})['browserContextId']
        self._contexts.add(ident)
        body_error = None
        try:
            yield StockContext(self, ident)
        except BaseException as error:
            body_error = error
            raise
        finally:
            # Do not forget a failed disposal: close() retries before Browser.close.
            if ident in self._contexts:
                try:
                    self.call('Target.disposeBrowserContext', {'browserContextId': ident})
                    self._contexts.remove(ident)
                except Exception as cleanup:
                    if body_error is not None:
                        body_error.add_note(f'Browser context disposal: {cleanup}')
                    else:
                        raise

    def _remember_owned(self):
        """Track PID/start plus the durable run session/group and anchored Snap
        scope. A profile-linked browser process must actually be visible.
        Scan only same-UID process metadata; never signal a name or group.
        """
        issues = []
        if not self.profile or not Path('/proc/self/stat').is_file():
            self._scan_issues = sorted(set(self._scan_issues + ['Host-visible process inventory unavailable']))
            return
        rows = {}
        for p in Path('/proc').glob('[0-9]*'):
            pid = int(p.name)
            try:
                if p.stat().st_uid != os.getuid():
                    continue
                f = (p/'stat').read_text().rsplit(')', 1)[1].split()
                start, parent, group, session = int(f[19]), int(f[1]), int(f[2]), int(f[3])
                if self._launch_floor is None or start < self._launch_floor:
                    continue
            except FileNotFoundError:
                continue
            except (OSError, ValueError, IndexError) as err:
                if pid in self._owned or pid == self._session:
                    issues.append(f'Owned PID {pid} stat unavailable: {type(err).__name__}')
                continue
            belongs = (self._session is not None and
                       (session == self._session or group == self._group_at_launch))
            known = belongs or self._owned.get(pid) == start
            try:
                scope = (p/'cgroup').read_text().strip()
            except FileNotFoundError:
                continue
            except OSError as err:
                scope = None
                if known:
                    issues.append(f'Owned PID {pid} cgroup unavailable: {type(err).__name__}')
            anchored_scope = scope is not None and scope in self._snap_scope
            try:
                name = (p/'comm').read_text().strip()
            except FileNotFoundError:
                continue
            except OSError as err:
                name = ''
                if known or anchored_scope:
                    issues.append(f'Owned PID {pid} name unavailable: {type(err).__name__}')
            match = False
            is_browser = name in ('chrome', 'chromium', 'chromium-browser', 'chrome_crashpad', 'chromium-headless-shell')
            if is_browser:
                cmd_read = fd_read = False
                try:
                    match = str(self.profile) in (p/'cmdline').read_bytes().decode(errors='replace')
                    cmd_read = True
                except OSError:
                    pass
                if not match:
                    try:
                        for fd in (p/'fd').iterdir():
                            try:
                                target = os.readlink(fd)
                                if target.startswith(str(self.profile)+'/'):
                                    match = True
                                    break
                            except OSError:
                                continue
                        fd_read = True
                    except OSError:
                        pass
                if (known or anchored_scope) and not (cmd_read or fd_read):
                    issues.append(f'Owned browser PID {pid} profile metadata unavailable')
                if match and name not in ('chrome_crashpad',):
                    self._profile_anchor[pid] = start
                    if scope and 'snap.chromium.chromium-' in scope and scope.endswith('.scope'):
                        self._snap_scope.add(scope)
            rows[pid] = (start, parent, scope, match, belongs)
        # Re-evaluate all rows now that the profile anchor's dedicated Snap
        # scope is known. PID start-time identity protects against reuse.
        for pid, (start, parent, scope, match, belongs) in rows.items():
            if match or belongs or (scope is not None and scope in self._snap_scope):
                self._owned[pid] = start
        changed = True
        while changed:
            changed = False
            for pid, (start, parent, _, _, _) in rows.items():
                if (pid not in self._owned and parent in rows and
                        self._owned.get(parent) == rows[parent][0]):
                    self._owned[pid] = start
                    changed = True
        # An earlier inability to inspect an owned process is not erased by
        # its later disappearance. Retain the uncertainty and fail closed.
        self._scan_issues = sorted(set(self._scan_issues + issues))

    def _remaining(self):
        self._remember_owned()
        alive = []
        for pid, start in self._owned.items():
            try:
                fields = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()
                if int(fields[19]) == start:
                    alive.append(pid)
            except FileNotFoundError:
                pass
            except (OSError, ValueError, IndexError) as err:
                self._scan_issues.append(f'Owned PID {pid} exit cannot be verified: {type(err).__name__}')
        return sorted(alive)

    def _save_startup_failure(self, receipt):
        # Preserve the exact captured stderr/stdout even when startup fails
        # before a DevTools endpoint or a page exists.
        if self._startup_error is None:
            return
        parent = self.evidence_dir or self.directory.parent/'failed-runs'
        parent.mkdir(parents=True, exist_ok=True)
        dest = parent/self.directory.name
        dest.mkdir(exist_ok=False)
        if (self.directory/'chromium.log').is_file():
            shutil.copyfile(self.directory/'chromium.log', dest/'chromium-startup.log')
        receipt['startup_failure_directory'] = str(dest)
        self._failure_artifact = dest
        (dest/'startup-failure.json').write_text(json.dumps(receipt, indent=2)+'\n')

    def close(self):
        if self.directory is None or self.cleanup_receipt is not None:
            return
        errors = []
        # Startup may have failed just after writing its own endpoint. No
        # other profile/port is consulted.
        if self.ws is None and self.profile and (self.profile/'DevToolsActivePort').is_file():
            try:
                self._connect()
            except Exception as e:
                errors.append(f'Owned DevTools reconnect: {e}')
        self._remember_owned()
        if self.ws is not None:
            try:
                for ident in list(self._contexts):
                    try:
                        self.call('Target.disposeBrowserContext', {'browserContextId': ident})
                        self._contexts.remove(ident)
                    except Exception as e:
                        errors.append(f'Context disposal: {e}')
                # Browser-level endpoint, not just closing a page websocket.
                # This may close the connection before acknowledging the call.
                try:
                    self.call('Browser.close')
                except Exception:
                    pass
            finally:
                try:
                    self.ws.close()
                except Exception as e:
                    errors.append(f'Browser websocket close: {e}')
                finally:
                    self.ws = None
        elif self.proc and self.proc.poll() is None:
            # Startup before a CDP endpoint exists: only the exact owned
            # launcher, no process-name search/kill. Preserve on uncertainty.
            try:
                self.proc.terminate()
            except OSError as e:
                errors.append(f'Owned launcher termination: {e}')
        deadline = time.monotonic()+self.cleanup_timeout
        endpoint_open = self.port is not None
        remaining = self._remaining()
        while time.monotonic() < deadline:
            if self.proc:
                self.proc.poll()
            if self.port is not None:
                try:
                    self._http('json/version')
                    endpoint_open = True
                except Exception:
                    endpoint_open = False
            remaining = self._remaining()
            if not endpoint_open and not remaining and (self.proc is None or self.proc.poll() is not None):
                break
            time.sleep(.1)
        if self.log:
            self.log.close()
        launcher_exited = self.proc is None or self.proc.poll() is not None
        ownership_complete = (not self._scan_issues and
                              (bool(self._profile_anchor) if self.proc is not None else True))
        # A failed pre-ready launcher with no anchor can leave an escaped
        # process: do not assert complete ownership or delete its scratch.
        safe = ownership_complete and not endpoint_open and not remaining and launcher_exited
        if not safe:
            errors.append(f'Owned browser exit/ownership uncertain; retained scratch: {self.directory}')
        self.cleanup_receipt = {
            'launcher': str(self.executable), 'session_id': self._session,
            'process_group_id': self._group_at_launch, 'profile_anchors': len(self._profile_anchor),
            'profile_anchor_pid_start_ticks': self._profile_anchor,
            'owned_pid_start_ticks': self._owned, 'dedicated_snap_scope_count': len(self._snap_scope),
            'owned_process_count': len(self._owned), 'remaining_owned_pids': remaining,
            'ownership_complete': ownership_complete, 'process_scan_issues': self._scan_issues,
            'endpoint_closed': not endpoint_open, 'launcher_exit': None if self.proc is None else self.proc.poll(),
            'scratch_removed': False, 'cleanup_errors': errors, 'startup_error': self._startup_error,
        }
        if safe:
            # On pre-ready failure keep log and receipt before removing only
            # our own scratch. Failed preservation leaves the scratch intact.
            try:
                self._save_startup_failure(self.cleanup_receipt)
            except Exception as e:
                errors.append(f'Startup log preservation: {e}')
                safe = False
        else:
            try:
                self._save_startup_failure(self.cleanup_receipt)
            except Exception as e:
                errors.append(f'Startup log preservation: {e}')
        if safe:
            shutil.rmtree(self.directory)
            self.cleanup_receipt['scratch_removed'] = not self.directory.exists()
            if self._failure_artifact is not None:
                (self._failure_artifact/'startup-failure.json').write_text(json.dumps(self.cleanup_receipt, indent=2)+'\n')
        if errors or not safe:
            raise RuntimeError(str(self.cleanup_receipt))

    def __exit__(self, typ, error, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if error is not None:
                error.add_note(f'Run-owned browser cleanup: {cleanup}')
            else:
                raise
        return False


class StockContext:
    def __init__(self, browser, ident):
        self.browser, self.ident = browser, ident

    def page(self):
        target = self.browser.call('Target.createTarget', {
            'url': 'about:blank', 'browserContextId': self.ident
        })['targetId']
        session = self.browser.call('Target.attachToTarget', {'targetId': target, 'flatten': True})['sessionId']
        page = StockPage(self.browser, session)
        for domain in ('Page', 'Runtime', 'Network'):
            page.call(f'{domain}.enable')
        return page


class StockPage:
    def __init__(self, browser, session):
        self.browser, self.session = browser, session

    def call(self, method, params=None):
        return self.browser.call(method, params, session_id=self.session)

    def goto(self, url):
        u = urllib.parse.urlsplit(url)
        if not (u.scheme == 'file' and not u.netloc and
                Path(urllib.parse.unquote(u.path)).resolve().is_relative_to(self.browser.directory)):
            raise ValueError('Only standalone local fixtures staged in this run are supported')
        result = self.call('Page.navigate', {'url': url})
        if result.get('errorText'):
            raise CDPError(result['errorText'])

    def evaluate(self, expression, *, await_promise=True):
        reply = self.call('Runtime.evaluate', {'expression': expression, 'returnByValue': True,
                                               'awaitPromise': await_promise})
        if 'exceptionDetails' in reply:
            details = reply['exceptionDetails']
            raise CDPError(details.get('exception', {}).get('description', details.get('text', 'Evaluation failed')))
        return reply['result'].get('value')

    def wait_for(self, expression, timeout=120):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            if self.evaluate(expression):
                return
            raised = [e for e in self.events if e.get('method') == 'Runtime.exceptionThrown']
            if raised:
                details = raised[-1]['params']['exceptionDetails']
                raise CDPError(details.get('exception', {}).get('description', details.get('text', 'Page exception')))
            time.sleep(.1)
        raise TimeoutError(f'Run-owned page was not ready: {expression}')

    @property
    def events(self):
        return [m for m in self.browser._events if m.get('sessionId') == self.session]
