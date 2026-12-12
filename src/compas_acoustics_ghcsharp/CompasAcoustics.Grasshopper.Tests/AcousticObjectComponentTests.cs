using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Http;
using CompasAcoustics.Pb;
using Grasshopper.Kernel;
using Grasshopper.Kernel.Types;
using Rhino.Geometry;
using Xunit;

namespace CompasAcoustics.Grasshopper.Tests
{
    /// <summary>The Acoustic Object's strip: the total area of every surface of a solution (issue #78).</summary>
    [Collection("worker override")]
    public class AcousticObjectComponentTests : IDisposable
    {
        private readonly string _home = Directory.CreateTempSubdirectory("compas_acoustics_home_").FullName;
        private readonly Queue<double> _sides = new();

        public AcousticObjectComponentTests()
        {
            var python = Path.Combine(_home, "python");
            File.WriteAllText(python, "");
            Worker.Override = new Worker(new FakeStarter(), (uri, token) => new WorkerClient(uri, token, new FakeHandler((request, body) =>
            {
                var path = request.RequestUri!.AbsolutePath;
                if (path == "/ping")
                    return FakeHandler.Pong();
                if (path == "/api/info")
                    return FakeHandler.Result(new Dictionary<string, object?> { ["compas_acoustics"] = Versions.Library, ["schema"] = Schema.Hash, ["hybrid"] = true });
                return path == "/api/make_acoustic_object" ? Square(_sides.Dequeue()) : FakeHandler.Result(null);
            })), name => name == Worker.PythonVariable ? python : null, _home, TimeSpan.Zero);
        }

        public void Dispose()
        {
            Worker.Override = null;
            Directory.Delete(_home, true);
        }

        /// <summary>The worker's acoustic object: a square of side <paramref name="side"/>, whatever geometry came in.</summary>
        private static HttpResponseMessage Square(double side)
        {
            double[] P(double x, double y) => new[] { x, y, 0.0 };
            return FakeHandler.Result(new AcousticObjectData { Guid = "o", Mesh = TestMeshes.Quad(P(0, 0), P(side, 0), P(side, side), P(0, side)) });
        }

        private static FakeAccess Surface()
        {
            var access = new FakeAccess();
            access.Items["geometry"] = new GH_ObjectWrapper(new Polyline(new[] { new Point3d(0, 0, 0), new Point3d(1, 0, 0), new Point3d(1, 1, 0), new Point3d(0, 0, 0) }));
            access.Items["material"] = new MaterialGoo(new AcousticMaterialData { Name = "concrete" });
            return access;
        }

        private static void Call(GH_Component component, string method, params object?[] args) =>
            typeof(GH_Component).GetMethod(method, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.Invoke(component, args);

        /// <summary>One solution: Grasshopper calls SolveInstance once per item of the geometry list.</summary>
        private static void Solution(AcousticObjectComponent component, params FakeAccess[] iterations)
        {
            Call(component, "BeforeSolveInstance");
            foreach (var access in iterations)
                Call(component, "SolveInstance", access);
        }

        [Fact]
        public void AListOfSurfaces_ShowsTheirTotalArea()
        {
            _sides.Enqueue(2);
            _sides.Enqueue(4);
            var component = new AcousticObjectComponent();
            Solution(component, Surface(), Surface());
            Assert.Equal("Total area: 20 m²", component.Message);
        }

        [Fact]
        public void ANewSolution_StartsItsTotalFromZero()
        {
            _sides.Enqueue(2);
            _sides.Enqueue(4);
            _sides.Enqueue(3);
            var component = new AcousticObjectComponent();
            Solution(component, Surface(), Surface());
            Solution(component, Surface());
            Assert.Equal("Total area: 9 m²", component.Message);
        }

        [Fact]
        public void ASolutionWithoutGeometry_ClearsTheArea()
        {
            _sides.Enqueue(2);
            var component = new AcousticObjectComponent();
            Solution(component, Surface());
            var empty = Surface();
            empty.Items.Remove("geometry");
            Solution(component, empty);
            Assert.True(string.IsNullOrEmpty(component.Message));
        }
    }
}
