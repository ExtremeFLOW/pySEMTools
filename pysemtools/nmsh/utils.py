"""Helpers shared by the nmsh tools."""

__all__ = ["require_single_rank"]


def require_single_rank(comm, tool):
    """
    Refuse to run a serial tool on more than one rank.

    The mesh tools work on the whole mesh at once: the checker counts faces
    and edges from all vertex ids, the partitioners build a global graph and
    the converter numbers the points in order of first appearance. Running
    them under several ranks would only replicate the work, so they require
    a single rank instead of gathering a distributed mesh.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator of the run.
    tool : str
        Name used in the error message.

    Raises
    ------
    RuntimeError
        If ``comm`` has more than one rank.
    """
    if comm.Get_size() > 1:
        raise RuntimeError(
            f"{tool} works on the whole mesh and runs on a single rank; "
            f"launch it with one MPI rank (got {comm.Get_size()})"
        )
