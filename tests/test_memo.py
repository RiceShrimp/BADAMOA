"""Numbers kept while what they come from has not changed (``memo``)."""

from __future__ import annotations

from badamoa.hub import memo


def test_a_number_is_worked_out_again_only_when_its_stamp_changes(monkeypatch):
    memo.clear()
    asked = []

    def work(answer):
        return lambda: asked.append(answer) or answer

    assert memo.kept("a", 1, work(10)) == 10 and memo.kept("a", 1, work(11)) == 10
    assert memo.kept("a", 2, work(12)) == 12 and memo.kept("b", 2, work(13)) == 13
    assert memo.kept("a", 1, work(14)) == 14  # back as it was: only the last one is kept
    assert asked == [10, 12, 13, 14]
    # no answer yet is asked for again
    assert memo.kept("c", 1, work(None)) is None and memo.kept("c", 1, work(0)) == 0 and memo.kept("c", 1, work(1)) == 0
    # not more than so many: the ones longest unchanged go
    monkeypatch.setattr(memo, "MOST", 2)
    assert memo.kept("d", 1, work(20)) == 20 and memo.kept("a", 1, work(21)) == 21
    memo.clear()
    assert memo.kept("d", 1, work(22)) == 22
