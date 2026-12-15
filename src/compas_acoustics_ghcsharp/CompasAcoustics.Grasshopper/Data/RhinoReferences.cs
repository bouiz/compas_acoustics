using System;
using System.Collections.Concurrent;
using System.Collections.Generic;

namespace CompasAcoustics.Grasshopper
{
    /// <summary>
    /// The Rhino object each acoustic object was made from, by the acoustic object's guid, for Export Simulation's
    /// <c>external_id</c>. A table of this Rhino session: the acoustic object goos are rebuilt from protobuf on their way to the
    /// scene, and an opened definition fills it again as its Acoustic Object components solve.
    /// </summary>
    public static class RhinoReferences
    {
        private static readonly ConcurrentDictionary<string, Guid> Ids = new();

        /// <summary>Remember that the acoustic object <paramref name="objectGuid"/> was made from the Rhino object <paramref name="rhinoId"/>.</summary>
        public static void Remember(string objectGuid, Guid rhinoId)
        {
            if (!string.IsNullOrEmpty(objectGuid) && rhinoId != Guid.Empty)
                Ids[objectGuid] = rhinoId;
        }

        /// <summary>The Rhino id of each of <paramref name="objectGuids"/> that came from the Rhino document, as text, by acoustic object guid.</summary>
        public static Dictionary<string, object?> Of(IEnumerable<string> objectGuids)
        {
            var found = new Dictionary<string, object?>();
            foreach (var guid in objectGuids)
                if (Ids.TryGetValue(guid, out var id))
                    found[guid] = id.ToString("D");
            return found;
        }
    }
}
