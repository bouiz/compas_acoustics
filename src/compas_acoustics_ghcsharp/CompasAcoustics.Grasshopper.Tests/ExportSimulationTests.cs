using System;
using System.Collections.Generic;
using System.IO;
using Xunit;

namespace CompasAcoustics.Grasshopper.Tests
{
    public class ExportSimulationTests
    {
        [Theory]
        [InlineData("office.zip", "office")]
        [InlineData("office.ZIP", "office")]
        [InlineData("office", "office")]
        [InlineData("office.v2", "office.v2")]
        public void Target_IsTheFolderTheChosenFileStandsFor(string chosen, string folder)
        {
            var root = Path.GetTempPath();
            Assert.Equal(Path.Combine(root, folder), ExportSimulationComponent.Target(Path.Combine(root, chosen)));
        }

        [Fact]
        public void RhinoReferences_GiveTheRhinoIdsOfRememberedObjectsOnly()
        {
            var referenced = Guid.NewGuid().ToString();
            var drawn = Guid.NewGuid().ToString();
            var rhino = Guid.NewGuid();
            RhinoReferences.Remember(referenced, rhino);
            RhinoReferences.Remember(drawn, Guid.Empty);
            Assert.Equal(new Dictionary<string, object?> { [referenced] = rhino.ToString("D") }, RhinoReferences.Of(new[] { referenced, drawn }));
        }
    }
}
