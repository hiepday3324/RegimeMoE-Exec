"""Completion checks for G's full-episode Monte Carlo returns and evaluation."""


def require_complete_episode(info):
    """Reject explicit external cutoffs rather than treating them as terminals.

    The ABIDES adapter reports a kernel stop separately from parent completion
    and the execution deadline. Its terminal reward has already been applied,
    so bootstrapping that partial result would also change the return target.
    Metadata-free legacy/injected environments retain their existing contract.
    """
    reason = (info.get('timing') or {}).get('termination_reason')
    if reason == 'kernel_stop' or info.get('TimeLimit.truncated', False):
        raise RuntimeError(
            'incomplete generalist episode: {} before execution completion; '
            'full-episode returns and evaluation require a genuine terminal state'
            .format(reason or 'TimeLimit.truncated'))
