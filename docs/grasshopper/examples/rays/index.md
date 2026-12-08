# Visualise rays

Rays traced from a source through a room for display, first in every direction, then into a spotlight cone. Press
Play to watch them grow as the sound travels.

Download the definition: [rays.ghx](rays.ghx)

![The definition on the Grasshopper canvas](canvas.png)

## Walkthrough

1. **Materials and objects.** [Material Library](../../components/CA_Material_Library.md) picks a material, and
   [Acoustic Object](../../components/CA_Acoustic_Object.md) gives it to the room's surfaces. Together, the surfaces
   enclose the room.
2. **Source and receiver.** [Source](../../components/CA_Source.md) emits the sound and
   [Receiver](../../components/CA_Receiver.md) listens to it. A curve sets each one's position and the direction it
   faces.
3. **Scene.** [Acoustic Scene](../../components/CA_Model.md) collects the object, the source and the receiver into one
   model.
4. **Rays in every direction.** The upper [Visualise Rays](../../components/CA_Visualise_Rays.md) traces rays from the
   source in every direction. **Play** draws them as they grow, the time slider scrubs through them, Speed sets how fast
   they grow, and Order sets the highest reflection order it draws. The Scattering button adds the scattered rays.

   ![Rays in every direction, growing from the source](viewport.gif)

5. **Rays into a cone.** The lower Visualise Rays sends the rays into a cone instead: a panel sets its axis and a slider
   its angle.

   ![Rays into a cone, growing from the source](viewport_dir_angle.gif)

The same idea in Python: [Visualise the specular rays](../../../python/examples/rays/index.md).
