using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Threading;
using Grasshopper.Kernel;
using Xunit;

namespace CompasAcoustics.Grasshopper.Tests
{
    public class WorkerTests : IDisposable
    {
        private readonly string _home = Directory.CreateTempSubdirectory("compas_acoustics_home_").FullName;
        private readonly string _python;
        private readonly FakeStarter _starter = new();
        private string _version = Versions.Library;
        private string _schema = Schema.Hash;
        private int _pingsBeforeUp;
        private int _foreignPongs;
        private int _shutdowns;
        private int _refusals;

        public WorkerTests()
        {
            _python = Path.Combine(_home, "python");
            File.WriteAllText(_python, "");
        }

        public void Dispose() => Directory.Delete(_home, true);

        private HttpResponseMessage Answer(HttpRequestMessage request, byte[] body)
        {
            var path = request.RequestUri!.AbsolutePath;
            if (path == "/ping")
            {
                if (_pingsBeforeUp-- > 0) throw new HttpRequestException("refused");
                if (_foreignPongs-- > 0)
                    return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent("pong 0123456789abcdef") };
                return FakeHandler.Pong();
            }
            if (path == "/shutdown")
            {
                _shutdowns++;
                return new HttpResponseMessage(HttpStatusCode.OK);
            }
            if (path == "/api/info")
                return FakeHandler.Result(new Dictionary<string, object?>
                {
                    ["compas_acoustics"] = _version, ["schema"] = _schema, ["speed_of_sound"] = 343.0, ["hybrid"] = true,
                });
            if (_refusals-- > 0) throw new HttpRequestException("Connection refused");
            return FakeHandler.Result("answered");
        }

        [Fact]
        public void StopAll_AsksEveryRecordedWorkerToShutDownAndForgetsThem()
        {
            var folder = Path.Combine(_home, ".compas_acoustics", "workers");
            Directory.CreateDirectory(folder);
            var alive = Path.Combine(folder, "1.json");
            var broken = Path.Combine(folder, "2.json");
            File.WriteAllText(alive, "{\"pid\": 1, \"port\": 5000, \"token\": \"secret\"}");
            File.WriteAllText(broken, "not json");
            var asked = new List<string>();
            var worker = new Worker(_starter, (uri, token) => new WorkerClient(uri, token, new FakeHandler((request, body) =>
            {
                asked.Add(request.RequestUri!.ToString());
                File.Delete(alive);
                return new HttpResponseMessage(HttpStatusCode.OK);
            })), _ => null, _home, TimeSpan.Zero);

            worker.StopAll();

            Assert.Equal(new[] { "http://127.0.0.1:5000/shutdown" }, asked);
            Assert.Empty(Directory.GetFiles(folder));
        }

        private Worker Make(Func<string, string?>? getEnv = null) =>
            new Worker(_starter, (uri, token) => new WorkerClient(uri, token, new FakeHandler(Answer)),
                getEnv ?? (name => name == "COMPAS_ACOUSTICS_WORKER_PYTHON" ? _python : null), _home, TimeSpan.Zero);

        [Fact]
        public void AnotherWorkerOnThePort_StartsThisOneOnAnother()
        {
            _foreignPongs = 1;
            var worker = Make();
            worker.EnsureStarted();
            Assert.Equal(WorkerState.Running, worker.State);
            Assert.Equal(2, _starter.Processes.Count);
            Assert.True(_starter.Processes[0].Killed);
            Assert.False(_starter.Processes[1].Killed);
        }

        [Fact]
        public void AnotherWorkerOnEveryPort_Fails()
        {
            _foreignPongs = 3;
            var error = Assert.Throws<WorkerException>(() => Make().EnsureStarted());
            Assert.Contains("Another worker answered", error.Message);
            Assert.All(_starter.Processes, p => Assert.True(p.Killed));
        }

        [Fact]
        public void TheIdentityIsTheTokensHashAsTheWorkerSendsIt()
        {
            // python -c "import hashlib; print(hashlib.sha256(b'abc').hexdigest()[:16])"
            Assert.Equal("ba7816bf8f01cfea", WorkerClient.Identity("abc"));
        }

        [Fact]
        public void WorkerState_FollowsStartAndStop()
        {
            Assert.Equal(WorkerState.NotConfigured, Make(_ => null).State);
            var worker = Make();
            var changes = new List<WorkerState>();
            worker.StateChanged += () => changes.Add(worker.State);
            Assert.Equal(WorkerState.Stopped, worker.State);
            Assert.Null(worker.StartedAt);
            worker.EnsureStarted();
            Assert.Equal(WorkerState.Running, worker.State);
            Assert.NotNull(worker.StartedAt);
            Assert.Equal(_starter.Processes.Single().LogPath, worker.LogPath);
            worker.Restart();
            Assert.Equal(WorkerState.Running, worker.State);
            Assert.Equal(2, _starter.Processes.Count);
            worker.Stop();
            Assert.Equal(WorkerState.Stopped, worker.State);
            // the log of the last worker stays readable after it stopped
            Assert.Equal(_starter.Processes[1].LogPath, worker.LogPath);
            Assert.Equal(new[] { WorkerState.Running, WorkerState.Stopped, WorkerState.Running, WorkerState.Stopped },
                changes.Where(c => c != WorkerState.Starting).ToArray());
            Assert.Contains(WorkerState.Starting, changes);
        }

        [Fact]
        public void WorkerState_KeepsTheLastStartError()
        {
            _schema = "other";
            var worker = Make();
            Assert.Throws<WorkerException>(() => worker.EnsureStarted());
            Assert.Equal(WorkerState.Stopped, worker.State);
            Assert.Contains("press Install on the Worker component again", worker.LastError);
        }

        [Fact]
        public void ConfiguredPython_PrefersTheEnvironmentVariable()
        {
            Directory.CreateDirectory(Path.Combine(_home, ".compas_acoustics"));
            File.WriteAllText(Path.Combine(_home, ".compas_acoustics", "worker.json"), "{\"python\": \"/elsewhere\"}");
            Assert.Equal(_python, Worker.ConfiguredPython(name => name == "COMPAS_ACOUSTICS_WORKER_PYTHON" ? _python : null, _home));
        }

        [Fact]
        public void ConfiguredPython_ReadsWorkerJson()
        {
            Directory.CreateDirectory(Path.Combine(_home, ".compas_acoustics"));
            File.WriteAllText(Path.Combine(_home, ".compas_acoustics", "worker.json"), "{\"python\": \"" + _python.Replace("\\", "\\\\") + "\"}");
            Assert.Equal(_python, Worker.ConfiguredPython(name => null, _home));
        }

        [Fact]
        public void ConfiguredPython_IsNullWithoutAConfigOrWithAMissingFile()
        {
            Assert.Null(Worker.ConfiguredPython(name => null, _home));
            Assert.Null(Worker.ConfiguredPython(name => "/no/such/python", _home));
        }

        [Fact]
        public void Start_WithoutConfiguredPython_ThrowsWorkerException()
        {
            var error = Assert.Throws<WorkerException>(() => Make(name => null).Call("make_scene"));
            Assert.Equal("No worker: press Install on the Worker component.", error.Message);
            Assert.Empty(_starter.Started);
        }

        [Fact]
        public void Start_PassesTokenParentAndNoPythonPath()
        {
            Environment.SetEnvironmentVariable("PYTHONPATH", "/rhino/site-envs");
            try
            {
                var worker = Make();
                worker.Call("make_scene");
                var (python, args, env) = _starter.Started.Single();
                Assert.Equal(_python, python);
                Assert.Equal(new[] { "-m", "compas_acoustics.worker.service", "--port", worker.Port.ToString() }, args);
                Assert.Matches("^[0-9a-f]{32}$", env["COMPAS_ACOUSTICS_WORKER_TOKEN"]);
                Assert.Equal(Environment.ProcessId.ToString(), env["COMPAS_ACOUSTICS_WORKER_PARENT"]);
                Assert.True(env.ContainsKey("PYTHONPATH") && env["PYTHONPATH"] == null);
                Assert.True(env.ContainsKey("PYTHONHOME") && env["PYTHONHOME"] == null);
                Assert.Equal(343.0, worker.SpeedOfSound);
                Assert.True(worker.Hybrid);
            }
            finally
            {
                Environment.SetEnvironmentVariable("PYTHONPATH", null);
            }
        }

        [Fact]
        public void Start_WaitsForAColdWorker()
        {
            _pingsBeforeUp = 5;
            Assert.Equal("answered", Make().Call("make_scene"));
            Assert.True(Worker.ConnectionAttempts * 0.1 >= 60);
        }

        [Fact]
        public void Start_WhenTheProcessExits_SaysSoWithItsOutput()
        {
            _pingsBeforeUp = int.MaxValue;
            var worker = new Worker(new ExitingStarter(), (uri, token) => new WorkerClient(uri, token, new FakeHandler(Answer)),
                name => name == "COMPAS_ACOUSTICS_WORKER_PYTHON" ? _python : null, _home, TimeSpan.Zero);
            var error = Assert.Throws<WorkerException>(() => worker.Call("make_scene"));
            Assert.Contains("exited while starting", error.Message);
            Assert.Contains("ModuleNotFoundError: compas_acoustics", error.Message);
        }

        private sealed class ExitingStarter : IProcessStarter
        {
            public IWorkerProcess Start(string python, IReadOnlyList<string> args, IDictionary<string, string?> env) =>
                new FakeProcess { Exited = true, Log = "ModuleNotFoundError: compas_acoustics" };
        }

        [Fact]
        public void Start_WithOtherVersionOrSchema_StopsAndNamesBoth()
        {
            _version = "0.0.1";
            var error = Assert.Throws<WorkerException>(() => Make().Call("make_scene"));
            Assert.Contains("0.0.1", error.Message);
            Assert.Contains(Versions.Requirement, error.Message);
            Assert.Contains("press Install on the Worker component again", error.Message);
            Assert.Equal(1, _shutdowns);
            _version = Versions.Library;
            _schema = "0000";
            error = Assert.Throws<WorkerException>(() => Make().Call("make_scene"));
            Assert.Contains("0000", error.Message);
        }

        [Fact]
        public void Call_AfterConnectionRefused_RestartsOnce()
        {
            var worker = Make();
            worker.Call("make_scene");
            _refusals = 1;
            Assert.Equal("answered", worker.Call("make_scene"));
            Assert.Equal(2, _starter.Started.Count);
            Assert.True(_starter.Processes[0].Killed || _shutdowns > 0);
        }

        [Fact]
        public void Call_RefusedTwice_Throws()
        {
            var worker = Make();
            worker.Call("make_scene");
            _refusals = 2;
            Assert.Throws<HttpRequestException>(() => worker.Call("make_scene"));
        }

        [Fact]
        public void Stop_ShutsTheWorkerDownAndForgetsItsRecord()
        {
            var worker = Make();
            worker.Call("make_scene");
            var records = Path.Combine(_home, ".compas_acoustics", "workers");
            Directory.CreateDirectory(records);
            File.WriteAllText(Path.Combine(records, "1.json"), "{\"pid\": 1, \"port\": " + worker.Port + "}");
            File.WriteAllText(Path.Combine(records, "2.json"), "{\"pid\": 2, \"port\": 1}");
            worker.Stop();
            Assert.Equal(1, _shutdowns);
            Assert.Equal(new[] { "2.json" }, Directory.GetFiles(records).Select(Path.GetFileName).ToArray());
            worker.Stop();
            Assert.Equal(1, _shutdowns);
        }

        [Fact]
        public void EnsureStarted_StartsOnceAndReadsTheCapabilities()
        {
            var worker = Make();
            worker.EnsureStarted();
            worker.EnsureStarted();
            Assert.Single(_starter.Started);
            Assert.True(worker.Hybrid);
        }

        [Fact]
        public void Start_OfAWorkerThatAnswersButIsNotThisVersions_FailsAtOnceAndStopsIt()
        {
            // a worker of another compas_acoustics version answers the ping with an error status
            var worker = new Worker(_starter, (uri, token) => new WorkerClient(uri, token, new FakeHandler((request, body) =>
                    new HttpResponseMessage(HttpStatusCode.NotImplemented))),
                name => name == "COMPAS_ACOUSTICS_WORKER_PYTHON" ? _python : null, _home, TimeSpan.FromSeconds(10));
            var started = System.Diagnostics.Stopwatch.StartNew();
            var error = Assert.Throws<WorkerException>(() => worker.Call("make_scene"));
            Assert.True(started.Elapsed < TimeSpan.FromSeconds(5));
            Assert.Contains("press Install on the Worker component again", error.Message);
            Assert.True(_starter.Processes.Single().Killed);
        }

        [Fact]
        public void Start_WhenInfoFails_StopsTheProcess()
        {
            var worker = new Worker(_starter, (uri, token) => new WorkerClient(uri, token, new FakeHandler((request, body) =>
                    request.RequestUri!.AbsolutePath == "/ping" ? FakeHandler.Pong()
                    : FakeHandler.Answer(HttpStatusCode.NotFound, new Dictionary<string, object?> { ["error"] = "info is not part of the API." }))),
                name => name == "COMPAS_ACOUSTICS_WORKER_PYTHON" ? _python : null, _home, TimeSpan.Zero);
            Assert.Throws<WorkerException>(() => worker.Call("make_scene"));
            Assert.True(_starter.Processes.Single().Killed);
            Assert.NotEqual(WorkerState.Running, worker.State);
        }

        [Fact]
        public void ThePlugin_RequiresThePackageVersion()
        {
            var init = File.ReadAllText(Path.Combine(InteropTests.RepositoryRoot(), "src", "compas_acoustics", "__init__.py"));
            var python = System.Text.RegularExpressions.Regex.Match(init, "__version__ = \"([^\"]+)\"");
            Assert.True(python.Success, "__version__ is not in src/compas_acoustics/__init__.py");
            Assert.Equal(python.Groups[1].Value, Versions.Library);
        }

        [Theory]
        [InlineData("0.1.0", "0.1.0", true)]
        [InlineData("0.1.7", "0.1.0", true)]
        [InlineData("0.2.0", "0.1.0", false)]
        [InlineData("0.0.9", "0.1.0", false)]
        [InlineData("1.4.2", "1.2.0", true)]
        [InlineData("1.1.9", "1.2.0", false)]
        [InlineData("2.0.0", "1.2.0", false)]
        [InlineData(null, "1.2.0", false)]
        [InlineData("dev", "1.2.0", false)]
        public void Compatible_IsUpToTheNextBreakingRelease(string? version, string minimum, bool compatible) =>
            Assert.Equal(compatible, Versions.Compatible(version, minimum));
    }

    /// <summary>The Worker component's Install, with the confirmation and the installer stubbed.</summary>
    [Collection("worker override")]
    public class WorkerComponentTests : IDisposable
    {
        private readonly string _home = Directory.CreateTempSubdirectory("compas_acoustics_home_").FullName;
        private readonly string _installed;
        private readonly FakeStarter _starter = new();
        private readonly List<string> _asked = new();
        private readonly List<string> _installs = new();
        private string? _python;

        public WorkerComponentTests()
        {
            _installed = Path.Combine(_home, "python");
            Worker.Override = new Worker(_starter, (uri, token) => new WorkerClient(uri, token, new FakeHandler(Answer)),
                name => name == Worker.PythonVariable ? _python : null, _home, TimeSpan.Zero);
        }

        public void Dispose()
        {
            Worker.Override!.Stop();
            Worker.Override = null;
            Directory.Delete(_home, true);
        }

        private static HttpResponseMessage Answer(HttpRequestMessage request, byte[] body) => request.RequestUri!.AbsolutePath switch
        {
            "/ping" => FakeHandler.Pong(),
            "/api/info" => FakeHandler.Result(new Dictionary<string, object?> { ["compas_acoustics"] = Versions.Library, ["schema"] = Schema.Hash, ["hybrid"] = true }),
            "/api/broken_off" => throw new HttpRequestException("connection reset"),
            _ => new HttpResponseMessage(HttpStatusCode.OK),
        };

        private void InstallAWorker()
        {
            File.WriteAllText(_installed, "");
            _python = _installed;
        }

        private WorkerComponent Make(bool confirm, Action<Action<string>>? install = null) => new()
        {
            ConfirmReplace = python =>
            {
                _asked.Add(python);
                return confirm;
            },
            Installer = (worker, log) =>
            {
                lock (_installs)
                    _installs.Add("install");
                (install ?? (l => { InstallAWorker(); l("installed"); }))(log);
            },
        };

        private static void Solve(WorkerComponent component) =>
            typeof(GH_Component).GetMethod("SolveInstance", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                .Invoke(component, new object[] { new FakeAccess() });

        private static void AwaitInstalled(WorkerComponent component) =>
            Assert.True(SpinWait.SpinUntil(() => !component.Installing, TimeSpan.FromSeconds(10)));

        [Fact]
        public void Install_WithAWorkerInstalled_AsksFirst_AndLeavesItWhenDeclined()
        {
            InstallAWorker();
            var component = Make(confirm: false);

            component.OnButton("install");

            Assert.True(component.HandlesButton("install"));
            Assert.Equal(new[] { _installed }, _asked);
            Assert.Empty(_installs);
            Assert.False(component.Installing);
            Assert.Empty(_starter.Started);
        }

        [Fact]
        public void Install_WithAWorkerInstalled_ReplacesItWhenConfirmed_AndStartsTheNewOne()
        {
            InstallAWorker();
            var component = Make(confirm: true);

            component.OnButton("install");
            AwaitInstalled(component);

            Assert.Equal(new[] { _installed }, _asked);
            Assert.Equal(new[] { "install" }, _installs);
            Assert.Equal(WorkerState.Running, Worker.Instance.State);
            Assert.Equal(_installed, _starter.Started.Single().python);
        }

        [Fact]
        public void Install_WithoutAWorker_InstallsWithoutAsking()
        {
            var component = Make(confirm: false);

            component.OnButton("install");
            AwaitInstalled(component);

            Assert.Empty(_asked);
            Assert.Equal(new[] { "install" }, _installs);
            Assert.Equal(WorkerState.Running, Worker.Instance.State);
        }

        [Fact]
        public void Install_ThatFails_SaysWhy_AndStartsNoWorker()
        {
            var component = Make(confirm: true, install: _ => throw new WorkerException("uv venv failed with exit code 3."));

            component.OnButton("install");
            AwaitInstalled(component);
            Solve(component);

            Assert.Equal(new[] { "uv venv failed with exit code 3." }, component.RuntimeMessages(GH_RuntimeMessageLevel.Error).ToArray());
            Assert.Empty(_starter.Started);
        }

        [Fact]
        public void WhileInstalling_InstallAndRestartRest_AndOpenLogDoesNot()
        {
            using var release = new ManualResetEventSlim();
            var component = Make(confirm: true, install: _ => release.Wait(TimeSpan.FromSeconds(10)));

            component.OnButton("install");
            Assert.True(component.Installing);
            Assert.False(component.ControlEnabled("install"));
            Assert.False(component.ControlEnabled("restart"));
            Assert.True(component.ControlEnabled("open_log"));
            component.OnButton("install");
            release.Set();
            AwaitInstalled(component);

            Assert.Equal(new[] { "install" }, _installs);
            Assert.True(component.ControlEnabled("install"));
        }

        [Fact]
        public void WhileInstalling_NothingStartsAWorker()
        {
            InstallAWorker();
            using var release = new ManualResetEventSlim();
            var component = Make(confirm: true, install: _ => release.Wait(TimeSpan.FromSeconds(10)));

            component.OnButton("install");
            try
            {
                foreach (var start in new Action[] { () => Worker.Instance.Call("version"), Worker.Instance.EnsureStarted, Worker.Instance.Restart })
                    Assert.Contains("being installed", Assert.Throws<WorkerException>(start).Message);
                Assert.Empty(_starter.Started);
                Assert.Null(Worker.Instance.LastError);
            }
            finally
            {
                release.Set();
            }
            AwaitInstalled(component);

            Assert.Equal(WorkerState.Running, Worker.Instance.State);
            Assert.Single(_starter.Started);
        }

        [Fact]
        public void ACallTheInstallationBreaksOff_IsNotSentToAnotherWorker()
        {
            InstallAWorker();
            Worker.Instance.EnsureStarted();
            using var release = new ManualResetEventSlim();
            var component = Make(confirm: true, install: _ => release.Wait(TimeSpan.FromSeconds(10)));

            component.OnButton("install");
            try
            {
                Assert.Contains("being installed", Assert.Throws<WorkerException>(() => Worker.Instance.Call("broken_off")).Message);
                Assert.Single(_starter.Started);
            }
            finally
            {
                release.Set();
            }
            AwaitInstalled(component);
        }

        [Fact]
        public void WhileInstalling_RestartLeavesARunningWorker()
        {
            InstallAWorker();
            Worker.Instance.EnsureStarted();
            using var release = new ManualResetEventSlim();
            var component = Make(confirm: true, install: _ => release.Wait(TimeSpan.FromSeconds(10)));

            component.OnButton("install");
            try
            {
                Assert.Throws<WorkerException>(Worker.Instance.Restart);
                Assert.Equal(WorkerState.Running, Worker.Instance.State);
            }
            finally
            {
                release.Set();
            }
            AwaitInstalled(component);
        }

        [Fact]
        public void EveryWorkerComponent_ShowsTheOneInstallation()
        {
            using var release = new ManualResetEventSlim();
            var first = Make(confirm: true, install: log =>
            {
                log("fetching");
                release.Wait(TimeSpan.FromSeconds(10));
                throw new WorkerException("uv venv failed with exit code 3.");
            });
            var second = Make(confirm: true);

            first.OnButton("install");
            try
            {
                Assert.True(second.Installing);
                Assert.False(second.ControlEnabled("install"));
                Assert.False(second.ControlEnabled("restart"));
                second.OnButton("install");
            }
            finally
            {
                release.Set();
            }
            AwaitInstalled(first);

            Assert.Equal(new[] { "install" }, _installs);
            // placed after the installation: it still has its log and its error
            var third = Make(confirm: true);
            Solve(third);
            Assert.Equal("fetching\nuv venv failed with exit code 3.", Worker.Instance.InstallLog);
            Assert.Equal(new[] { "uv venv failed with exit code 3." }, third.RuntimeMessages(GH_RuntimeMessageLevel.Error).ToArray());
        }

        [Fact]
        public void TheInstallError_IsAWarningWhileAWorkerRuns_AndGoesWhenOneStarts()
        {
            InstallAWorker();
            Worker.Instance.EnsureStarted();
            var component = Make(confirm: true, install: _ => throw new WorkerException("python3.9 -I failed with exit code 3."));

            component.OnButton("install");
            AwaitInstalled(component);
            Solve(component);
            Assert.Empty(component.RuntimeMessages(GH_RuntimeMessageLevel.Error));
            Assert.Equal(new[] { "python3.9 -I failed with exit code 3." }, component.RuntimeMessages(GH_RuntimeMessageLevel.Warning).ToArray());

            Worker.Instance.Restart();
            component.ClearRuntimeMessages();
            Solve(component);
            Assert.Empty(component.RuntimeMessages(GH_RuntimeMessageLevel.Warning));
        }
    }
}
