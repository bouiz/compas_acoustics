# A simple simulation in a shoebox room

A box-shaped room of 120 m³, with different materials on its floor, ceiling, and walls, one source and one receiver,
simulated with image sources and ray tracing. The definition plots the reverberation time T30 of the pair per
octave band.

Download the definition: [simple_simulation_shoebox.ghx](simple_simulation_shoebox.ghx)

![The definition on the Grasshopper canvas](canvas.png)

![The room, its source and its receiver in the Rhino viewport](viewport.png)

## Walkthrough

1. **Materials.** [Material Library](../../components/CA_Material_Library.md) picks ready-made materials, and [Construct
   Material](../../components/CA_Construct_Material.md) makes a custom one from absorption and scattering coefficients.
2. **Objects.** [Acoustic Object](../../components/CA_Acoustic_Object.md) gives each surface of the room a material.
   Together, the objects enclose the room.
3. **Source and receiver.** [Source](../../components/CA_Source.md) emits the sound and
   [Receiver](../../components/CA_Receiver.md) listens to it. A curve sets each one's position and the direction it
   faces.
4. **Scene.** [Acoustic Scene](../../components/CA_Model.md) collects the objects, the source and the receiver into one
   model.
5. **Simulation.** [Simulate Mono](../../components/CA_Simulate_Mono.md) computes the sound at the receiver when you
   press **Run**.
6. **Analysis.** [Analyse Impulse Response](../../components/CA_Analyse_IR.md) derives room acoustic parameters from the
   result, and [Plot 2D](../../components/CA_Plot_2D.md) charts them.

The same example exists for [Python](../../../python/examples/simple_simulation_shoebox/index.md).
