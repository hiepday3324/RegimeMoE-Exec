"""Fine-tune independent F60/A60 clones of validation-selected scratch G60.

F accepts natural Strategic BUY resets; A accepts natural SELL resets. Both
execute SELL 60 lots. No forced direction, P0 filtering, router or evaluation.
"""
from __future__ import annotations

from regimemoe.training.strategic60 import strategic60_training_common as s


def main():
    args = s.arguments('specialists')
    if args.self_test:
        return s.self_tests()
    if args.preflight_only:
        return s.preflight(args, 'specialists')
    return s.specialists(args)


if __name__ == '__main__':
    main()
