# Benchmarks

Fixed rooms and one runner, so that two commits can be compared on the same work: how long a simulation takes, how
much memory it needs, and whether its results are still bit-identical. They are not tests of accuracy: none of the
rooms comes with measured data.

## Running

From the root of the repository, in an environment with the package installed (`pip install -e ".[dev]"`):

```bash
invoke bench                 # the quick set
invoke bench --set full      # the quick cases and larger ones
invoke bench --case hil      # only the cases whose name holds "hil"
invoke bench --repeats 3     # three runs per case; the shortest time counts
```

`python benchmarks/run.py --help` lists the options of the runner itself. Each run prints a Markdown table and writes
`benchmarks/results/<commit>_<set>.json` (`_filtered` with `--case`; not under version control) with the machine, the
versions, and per case its settings, times, peak memory, hash and the warnings of the simulation.

On a 22-core desktop with the library limited to 4 processes the quick set takes 10 to 15 minutes. The full set adds
cases with up to 16 sources and 100000 rays per source and takes about an hour; its hybrid cases need up to 9 GB of
free memory. A case that fails is listed as failed and the others still run.

The `ambisonics` cases need Python >= 3.11 with `pyFDN` and `spharpy`; elsewhere they are listed as skipped.

## Comparing two commits

Close other work on the machine, then run both commits with the same runner, rooms and options. To measure a commit
other than the one you are on, check it out beside the repository and put its source first on the path:

```bash
git worktree add ../compas_acoustics_before main
PYTHONPATH=../compas_acoustics_before/src python benchmarks/run.py --repeats 3 --output before.json
python benchmarks/run.py --repeats 3 --output after.json
python benchmarks/run.py --compare before.json after.json
```

In PowerShell, set `$env:PYTHONPATH = "..\compas_acoustics_before\src"` before the second command and remove it with
`Remove-Item Env:PYTHONPATH` after. The first line of each table names the commit that was measured: check it.

The comparison gives the times, their ratio, the memory and whether the results are `identical` or `different`.

## Quoting a result in a pull request

Paste the output of `--compare`, whole: its first two lines say which commits, which machine and which versions. Add
how many repeats were run and whether the machine was otherwise idle. A change that should not alter results quotes
`identical` for every case; one that should, says which cases differ and why.

## What the numbers mean

* **Time** is that of the `Scene.simulate` or `EnergyMap.from_scene` call, including the start of the processes the
  library uses. Imports and building the scene are not counted.
* **Peak memory** is the highest of the samples, taken every 0.1 s, of the resident set (Windows: working set) of the
  process and of every process it started, added up. Linux and macOS need `ps`. Shared pages count once per process, and a shorter spike can be
  missed.
* **Result** is the SHA-256 of the float64 values of the responses before normalisation, in the order of source and
  receiver names, or of the energy map's array. Every case is seeded with 42, so repeats on one machine give one hash;
  the runner reports it if they do not. Hashes from different machines, operating systems or library versions are not
  expected to match: compare on one machine.
* `--max-processes N` limits the processes the library starts, for a machine that is shared. The library has no
  setting for this, so the runner raises the memory it reserves per process. The results do not depend on the count;
  the times and the memory do, so quote it. The table's first line does.

## Cases

Every setting of a method is written out in `run.py`, so that a change of a default does not change the work. Add a
case or a room rather than changing one: an older result then still means what it said.

## Rooms

All in `rooms.py`. *Faces* are those drawn, *walls* those of the room the library builds from them (coplanar faces
merged, obstacle faces doubled).

| room | faces | walls | volume (m3) | sources | receivers | origin |
| --- | --- | --- | --- | --- | --- | --- |
| `shoebox` | 6 | 6 | 90 | 4 | 4 | built in code |
| `small_office` | 18 | 30 | 58 | 16 | 2 | built in code: a desk and a cabinet as obstacles |
| `large_hall` | 12 | 18 | 7128 | 16 | 2 | built in code: a stage block as obstacle |
| `l_corridor` | 8 | 8 | 281 | 16 | 2 | built in code: not convex |
| `hil_d24_1` | 376 | 274 | 552 | 2 | 3 | `hil_d24_1.obj` |

Their materials come from the library of the package, so an edit of one of those materials changes the results.

### HIL D 24.1

`hil_d24_1.obj` is a Rhino export (Y-up) of a model of lecture room HIL D 24.1 at ETH Hoenggerberg, with one group per
layer and the sources and receivers as points. No measurements of the room come with it: use it for timing and
regression only. The materials below are a plausible choice for the layer names, not a survey of the room.

| layer | material of the library | scattering | role |
| --- | --- | --- | --- |
| `concrete` | `unpainted_concrete` | library | boundary |
| `acoustic_plaster` | `acoustical_plaster_25mm` | library | boundary |
| `ceiling` | `ceiling_plasterboard` | 0.4 | boundary |
| `carpet` | `carpet_hairy` | library | obstacle |
| `plywood` | `wood_16mm` | 0.3 | obstacle |
| `plastic_chairs` | `chairs_unoccupied_plastic` | 0.4 | obstacle |
| `foam_chairs` | `chairs_medium_upholstered` | 0.4 | obstacle |
