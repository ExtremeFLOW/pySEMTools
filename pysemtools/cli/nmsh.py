#!/usr/bin/env python3
""" Command line tools for Neko .nmsh mesh files. """

import argparse
import os
import sys

from mpi4py import MPI


def _default_output(mesh, suffix):
    base, _ = os.path.splitext(mesh)
    return f"{base}{suffix}.nmsh"


def _parse_bool(value):
    s = value.lower()
    if s in (".true.", "true", "t", "1", "yes"):
        return True
    if s in (".false.", "false", "f", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"cannot parse '{value}' as a logical (.true./.false.)")


def check(args, comm):
    """Validate a mesh and report its sizes, zones and quality."""
    from pysemtools.nmsh import NmshMesh, NmshChecker  # pylint: disable=import-outside-toplevel

    nmsh = NmshMesh.from_file(args.mesh, comm)
    checker = NmshChecker(comm, nmsh)
    report = checker.check(jacobian=args.jacobian or args.write_zone_indices, lx=args.lx)
    if args.write_zone_indices:
        base, _ = os.path.splitext(args.mesh)
        checker.write_zone_indices(f"{base}_zones0.f00000", lx=args.lx)
    if not report.passed:
        print("Mesh check failed with one or several errors.", file=sys.stderr)
        return 1
    return 0


def partition(args, comm):
    """Partition a mesh and write a reordered mesh."""
    from pysemtools.nmsh import NmshMesh, NmshPartitioner  # pylint: disable=import-outside-toplevel

    out = args.output or _default_output(args.mesh, f"_{args.nparts}")
    nmsh = NmshMesh.from_file(args.mesh, comm)
    partitioner = NmshPartitioner(comm, nmsh)
    partitioner.partition(args.nparts, backend=args.backend, compute_stats=not args.no_stats)
    partitioner.reordered_mesh().write(out, comm=comm)
    return 0


def genbox(args, comm):
    """Generate a box mesh."""
    from pysemtools.nmsh import generate_box  # pylint: disable=import-outside-toplevel

    generate_box(
        args.output,
        (args.x0, args.x1, args.y0, args.y1, args.z0, args.z1),
        (args.nelx, args.nely, args.nelz),
        periodic=(args.px, args.py, args.pz),
        distributions=(args.dist_x, args.dist_y, args.dist_z),
        direct=args.direct,
        comm=comm,
    )
    return 0


def rea2nbin(args, comm):
    """Convert a NEKTON .re2 mesh to .nmsh."""
    from pysemtools.nmsh import re2_to_nmsh  # pylint: disable=import-outside-toplevel

    re2_to_nmsh(args.re2, args.output, periodic_tol=args.periodic_tol, comm=comm)
    return 0


def build_parser():
    """
    Build the argument parser with one sub command per tool.

    Returns
    -------
    argparse.ArgumentParser
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="pysemtools_nmsh",
        description="Tools for Neko .nmsh mesh files: validate, partition, generate and convert.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="validate a mesh and report sizes, zones and quality")
    p.add_argument("mesh", help="input .nmsh")
    p.add_argument("--jacobian", action="store_true", help="also check for non-positive Jacobians")
    p.add_argument(
        "--write-zone-indices",
        action="store_true",
        help="also write <mesh>_zones0.f00000 with the boundary labels (implies --jacobian)",
    )
    p.add_argument("--lx", type=int, default=3, help="GLL points per direction (default 3)")
    p.set_defaults(func=check)

    p = sub.add_parser(
        "partition",
        help="partition a mesh and write a reordered mesh whose linear read reproduces it",
    )
    p.add_argument("mesh", help="input .nmsh")
    p.add_argument("nparts", type=int, help="number of partitions")
    p.add_argument(
        "output", nargs="?", default=None, help="output .nmsh (default <base>_<nparts>.nmsh)"
    )
    p.add_argument(
        "--backend",
        choices=("spectral", "metis", "geometric"),
        default="spectral",
        help="partitioning algorithm (default spectral)",
    )
    p.add_argument(
        "--no-stats",
        action="store_true",
        help="skip the edge-cut report (with the geometric backend this also skips the dual graph)",
    )
    p.set_defaults(func=partition)

    p = sub.add_parser("genbox", help="generate a box mesh")
    for name in ("x0", "x1", "y0", "y1", "z0", "z1"):
        p.add_argument(name, type=float)
    for name in ("nelx", "nely", "nelz"):
        p.add_argument(name, type=int)
    for name in ("px", "py", "pz"):
        p.add_argument(
            name,
            nargs="?",
            type=_parse_bool,
            default=False,
            help=f"periodic in {name[1]} (.true./.false.)",
        )
    p.add_argument("--dist-x", default="uniform", help="'uniform' or a distribution file for x")
    p.add_argument("--dist-y", default="uniform", help="'uniform' or a distribution file for y")
    p.add_argument("--dist-z", default="uniform", help="'uniform' or a distribution file for z")
    p.add_argument(
        "--direct", action="store_true", help="closed-form grid lines (pre-2024 genmeshbox)"
    )
    p.add_argument("-o", "--output", default="box.nmsh", help="output .nmsh (default box.nmsh)")
    p.set_defaults(func=genbox)

    p = sub.add_parser("rea2nbin", help="convert a NEKTON .re2 mesh to .nmsh")
    p.add_argument("re2", help="input .re2")
    p.add_argument("output", nargs="?", default=None, help="output .nmsh (default <base>.nmsh)")
    p.add_argument(
        "--periodic-tol",
        type=float,
        default=None,
        help="tolerance for matching periodic corners (default NEKO_PERIODIC_TOL or 1e-7)",
    )
    p.set_defaults(func=rea2nbin)
    return parser


def main(argv=None):
    """
    Tools for Neko .nmsh mesh files.

    The tools are available as sub commands: ``check`` validates a mesh and reports its sizes,
    zones and quality; ``partition`` writes a reordered mesh whose contiguous element blocks are the
    partitions Neko will read; ``genbox`` generates a box mesh; ``rea2nbin`` converts a NEKTON .re2
    mesh. Run ``pysemtools_nmsh <command> --help`` for the options of each tool.

    Parameters
    ----------
    argv : list of str, optional
        Arguments to parse instead of ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit code, 0 on success.

    Examples
    --------
    >>> pysemtools_nmsh check box.nmsh --jacobian
    >>> pysemtools_nmsh partition box.nmsh 8 --backend metis
    >>> pysemtools_nmsh genbox 0 1 0 1 0 1 8 8 8 .true. .false. .false. -o box.nmsh
    >>> pysemtools_nmsh rea2nbin hemi.re2
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    comm = MPI.COMM_WORLD
    if comm.Get_size() > 1:
        if comm.Get_rank() == 0:
            print(
                "Error: the nmsh tools work on the whole mesh and run on a single rank; "
                f"launch pysemtools_nmsh with one MPI rank (got {comm.Get_size()})",
                file=sys.stderr,
            )
        return 1
    try:
        return args.func(args, comm)
    except (ValueError, RuntimeError, ImportError, OSError) as ex:
        print(f"Error: {ex}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
