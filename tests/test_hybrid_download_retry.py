import unittest
from types import SimpleNamespace
from axiom_gtc.download_retry import retry_download
class DownloadRetryTests(unittest.TestCase):
    def test_transient_wrapped_and_pinned(self):
        calls=[];delays=[]
        def fetch(model,*,revision):
            calls.append((model,revision))
            if len(calls)<3:
                e=RuntimeError('HTTP 429');e.response=SimpleNamespace(status_code=429,headers={'Retry-After':'10'})
                raise RuntimeError('snapshot unavailable') from e
            return '/pinned/snapshot'
        self.assertEqual(retry_download(fetch,'model',revision='fixed',_sleep=delays.append),'/pinned/snapshot')
        self.assertEqual(calls,[('model','fixed')]*3);self.assertEqual(delays,[10,15])
    def test_fail_closed(self):
        for status,header,n in ((403,'1',1),(429,'600',1),(503,'1',3)):
            calls=[]
            def fetch():
                calls.append(1)
                e=RuntimeError('download failure');e.response=SimpleNamespace(status_code=status,headers={'Retry-After':header});raise e
            with self.assertRaises(RuntimeError):retry_download(fetch,_sleep=lambda _:None)
            self.assertEqual(len(calls),n)
