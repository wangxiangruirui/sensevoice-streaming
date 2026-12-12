"""Independent slot oracle, including batches with mixed nominal tiers."""
import torch
from packed_plan import build_plan


def check_plan():
    for tiers in ([5, 7, 9], list(range(5, 17)), [10, 12, 16]):
        lengths = [8*c+3 for c in tiers]
        blocks = [[c]*8+[3] for c in tiers]
        for r in range(3):
            for floor in (0, 30):
                p = build_plan(lengths, blocks, tiers, r, 5, max(lengths), 'cpu', floor)
                width = max(tiers)+r
                assert p['keys'].size(1) == max(3*max(tiers), floor)+width
                row = 0
                for b, (n, c) in enumerate(zip(lengths, tiers)):
                    owners = []
                    for start in range(0, n, c):
                        size = min(c, n-start)
                        work = min(c+r, n-start)
                        local = list(range(row*width, row*width+work))
                        def valid(name):
                            return [i for i in p[name][row].tolist() if i >= 0]
                        assert valid('keys') == owners[-max(3*c, floor):]+local
                        assert valid('conv') == owners[-5:]+local
                        offset = b*max(lengths)+start
                        assert valid('source') == list(range(offset, offset+work))
                        owners.extend(local[:size])
                        row += 1
                    assert p['output'][b].tolist() == owners + [-1]*(max(lengths)-n)
    print('批宽、逐句注意力、FSMN、提交槽及尾块通过，C=5..16，R=0..2。', flush=True)


if __name__ == '__main__':
    check_plan()
