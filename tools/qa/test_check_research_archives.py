import unittest
from check_research_archives import validate

E = 'researches/Q8/e2/'
M = E + 'ARCHIVE-FILES.sha256'
D = E + 'archive-lineage.json'
R = E + 'README.md'
N = E + 'experiment.ipynb'
A = E + 'metrics.json'
H = '0' * 64


class ArchiveStructure(unittest.TestCase):
    def run_fixture(self, lines, *, remove=(), not_regular=(), modes=None, extra=None):
        paths = {p: '100644' for p in (M, D, R, N, A, E+'code.py', E+'manifest.sha256', E+'AUTHOR-MANIFEST.sha256')}
        contents = {M: lines}
        for p in remove:
            paths.pop(p)
        paths.update(modes or {})
        if extra:
            for p, text in extra.items():
                paths[p] = '100644'
                contents[p] = text
        return validate(paths, contents.__getitem__, lambda p: p not in not_regular)

    def test_valid_casefold_relative_and_binary_marker(self):
        self.assertEqual(self.run_fixture(H+'  ./metrics.json\n'+H+' *code.py\n'), (1, 2, 0, 1))

    def test_unsafe_paths(self):
        for member in ('../secret', './../secret', '/etc/a', 'C:/a', 'a\\b', '././a', 'nested/../a', 'nested//a', './'):
            with self.subTest(member=member), self.assertRaisesRegex(ValueError, 'Unsafe'):
                self.run_fixture(H+'  '+member+'\n')

    def test_duplicate_and_self_reference(self):
        for lines in (H+'  metrics.json\n'+H+'  ./metrics.json\n', H+'  ARCHIVE-FILES.sha256\n'):
            with self.assertRaisesRegex(ValueError, 'Self/duplicate'):
                self.run_fixture(lines)

    def test_missing_untracked_nonregular(self):
        for kwargs in ({'remove': (A,)}, {'not_regular': (A,)}, {'modes': {A: '120000'}}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, 'Missing/nonregular'):
                self.run_fixture(H+'  metrics.json\n', **kwargs)

    def test_reader_required(self):
        with self.assertRaisesRegex(ValueError, 'experiment.ipynb'):
            self.run_fixture(H+'  metrics.json\n', remove=(N,))

    def test_malformed_empty(self):
        with self.assertRaisesRegex(ValueError, 'Malformed'):
            self.run_fixture('bad checksum  metrics.json\n')
        with self.assertRaisesRegex(ValueError, 'Empty'):
            self.run_fixture('')

    def test_legacy_and_undeclared_named_left_unchanged(self):
        self.assertEqual(self.run_fixture('not a local manifest', remove=(D,)), (0, 0, 1, 1))

    def test_nested_phase_relative_to_manifest_directory(self):
        extra = {E+'phase/archive-manifest.sha256': H+'  phase-result.json\n',
                 E+'phase/archive-replay.md': 'scope', E+'phase/phase-result.json': 'data'}
        self.assertEqual(self.run_fixture(H+'  metrics.json\n', extra=extra), (2, 2, 0, 1))


if __name__ == '__main__':
    unittest.main()
