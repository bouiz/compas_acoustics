Every anechoic sound is first brought to the same integrated loudness, -23 LKFS (ITU-R BS.1770-4), whatever the level
setting, so that the level differences between sources come from the simulation and not from the recordings. Sounds
shorter than 400 ms, or too quiet to measure, keep their level, with a warning.

### Auralising several sources

When more than one source is chosen (Source on All in a scene with several sources, or several indices), Auralise adds
them at each receiver. A remark on the component says so.

* Each source plays the sound set on its [Source](CA_Source.md) component. A source without a sound is an error, and
  the sound chosen on Auralise is not used.
* There is one signal per receiver, in branch `{receiver}`. With Level on Relative, the gain comes from the same mix
  at every connected receiver.
* **Save auralisation** writes one file per receiver (`<name>_mic_<receiver>.wav`). **Save RIR** still writes every
  source-receiver pair.
