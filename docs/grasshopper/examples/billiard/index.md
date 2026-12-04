# Play rays as billiard balls

Rays traced from a source and played as balls, like a 3D billiard: each ball travels along its ray at the speed of
sound and changes colour at every reflection.

Download the definition: [billiard.ghx](billiard.ghx)

![The definition on the Grasshopper canvas](canvas.png)

![Balls travelling through the room](viewport.gif)

## Walkthrough

1. **Materials and objects.** [Material Library](../../components/CA_Material_Library.md) picks a material, and
   [Acoustic Object](../../components/CA_Acoustic_Object.md) gives it to the room's surfaces. Together, the surfaces
   enclose the room.
2. **Source and receiver.** [Source](../../components/CA_Source.md) emits the sound and
   [Receiver](../../components/CA_Receiver.md) listens to it. A curve sets each one's position and the direction it
   faces.
3. **Scene.** [Acoustic Scene](../../components/CA_Model.md) collects the object, the source and the receiver into one
   model.
4. **Billiard.** [Visualise Billiard](../../components/CA_Visualise_Billiard.md) sends balls from the source along the
   traced rays. **Play** sets them moving, the time slider scrubs through them, Speed sets how fast they travel, and
   Order sets the highest reflection order it shows.
