# Visualise specular reflections

The specular reflection paths from the source to the receiver of a room, the paths the image source method finds,
drawn one reflection order at a time.

Download the definition: [specular_reflections.ghx](specular_reflections.ghx)

![The definition on the Grasshopper canvas](canvas.png)

![The first order reflection paths in the Rhino viewport](viewport.png)

## Walkthrough

1. **Materials and objects.** [Material Library](../../components/CA_Material_Library.md) picks a material, and
   [Acoustic Object](../../components/CA_Acoustic_Object.md) gives it to the room's surfaces. Together, the surfaces
   enclose the room.
2. **Source and receiver.** [Source](../../components/CA_Source.md) emits the sound and
   [Receiver](../../components/CA_Receiver.md) listens to it. A curve sets each one's position and the direction it
   faces.
3. **Scene.** [Acoustic Scene](../../components/CA_Model.md) collects the object, the source and the receiver into one
   model.
4. **Reflections.** [Visualise Reflections](../../components/CA_Visualise_Reflections.md) draws the paths from the
   source to the receiver for the reflection order you choose on its body, one colour per order. Order 0 is the direct
   sound. The Source and Receiver dropdowns pick the pair; *All* draws every pair.

The same idea in Python: [Visualise the specular reflection paths](../../../python/examples/specular_reflections/index.md).
