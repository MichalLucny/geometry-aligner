[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $GeDiCheckout,
    [Parameter(Mandatory)] [string] $TeaserCheckout,
    [Parameter(Mandatory)] [string] $CudaToolkit,
    [Parameter(Mandatory)] [string] $EigenDir,
    [ValidateSet('All', 'GeDi', 'Teaser')] [string] $Backend = 'All',
    [string] $CudaArchitecture = $env:TORCH_CUDA_ARCH_LIST,
    [string] $Python = (Join-Path $PSScriptRoot '../../.venv/Scripts/python.exe'),
    [ValidateRange(1, 128)] [int] $Jobs = 2,
    [string] $PmcCheckout,
    [string] $TinyplyCheckout,
    [string] $SpectraCheckout
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$gediRevision = 'b3dd86776750d8221f89d39975118da9839b39f7'
$teaserRevision = '52a9c52ee7d4c838c5e8a75458c33178be5bfb70'
$eigenRevision = '3147391d946bb4b6c68edd901f2add6ac1f31f8c'
$pmcRevision = 'a2dfd612a501bca83c47206255dbbff619481f97'
$tinyplyRevision = 'c9bb690dfe5e9105961e9e28120c48c9ae084bc6'
$spectraRevision = '5c4fb1de050847988faaaaa50f60e7d3d5f16143'

function Invoke-Checked {
    param([string] $Program, [string[]] $Arguments)

    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw ('{0} {1} exited with code {2}' -f $Program, ($Arguments -join ' '), $LASTEXITCODE)
    }
}

function Copy-Revision {
    param([string] $Checkout, [string] $Revision, [string] $Destination)

    $Checkout = (Resolve-Path -LiteralPath $Checkout).Path
    $head = Invoke-Checked git @('-C', $Checkout, 'rev-parse', 'HEAD')
    if ($head -ne $Revision) {
        throw ('{0} is at {1}. Check out {2} for this build.' -f $Checkout, $head, $Revision)
    }
    Write-Host ('Staging {0} at {1}' -f $Checkout, $head)
    $archive = "$Destination.tar"
    Invoke-Checked git @('-C', $Checkout, 'archive', '--format=tar', "--output=$archive", $Revision)
    New-Item -ItemType Directory -Path $Destination | Out-Null
    Invoke-Checked tar @('-xf', $archive, '-C', $Destination)
    Remove-Item -LiteralPath $archive
}

function Replace-BuildText {
    param([string] $File, [string] $Old, [string] $New)

    $content = [IO.File]::ReadAllText($File).Replace([string][char]13, '')
    if (!$content.Contains($Old)) {
        throw "Expected upstream text was missing from $File."
    }
    [IO.File]::WriteAllText($File, $content.Replace($Old, $New))
}

function Set-PmcWindowsCompatibility {
    param([string] $Source)

    $cmake = Join-Path $Source 'CMakeLists.txt'
    Replace-BuildText $cmake 'target_compile_options(pmc PRIVATE' ('if(NOT MSVC)' + [char]10 + 'target_compile_options(pmc PRIVATE')
    Replace-BuildText $cmake 'target_include_directories(pmc PUBLIC' ('endif()' + [char]10 + 'target_include_directories(pmc PUBLIC')
    Replace-BuildText $cmake 'add_executable(pmc_main pmc_driver.cpp)' ('if(NOT WIN32)' + [char]10 + 'add_executable(pmc_main pmc_driver.cpp)')
    Replace-BuildText $cmake 'target_link_libraries(pmc_main pmc)' ('target_link_libraries(pmc_main pmc)' + [char]10 + 'endif()')
    Replace-BuildText $cmake 'target_link_libraries(pmc_main OpenMP::OpenMP_CXX)' ('if(TARGET pmc_main)' + [char]10 + 'target_link_libraries(pmc_main OpenMP::OpenMP_CXX)' + [char]10 + 'endif()')

    $input = Join-Path $Source 'include/pmc/pmc_input.h'
    Replace-BuildText $input '#include <unistd.h>' (@('#ifndef _WIN32', '#include <unistd.h>', '#endif') -join [char]10)
    Replace-BuildText $input '        input(int argc, char *argv[]) {' ('#ifndef _WIN32' + [char]10 + '        input(int argc, char *argv[]) {')
    Replace-BuildText $input ('};' + [char]10 + '} // namespace pmc') ('#endif' + [char]10 + '};' + [char]10 + '} // namespace pmc')

    $utils = Join-Path $Source 'pmc_utils.cpp'
    Replace-BuildText $utils '#include <dirent.h>' (@('#ifndef _WIN32', '#include <dirent.h>', '#endif') -join [char]10)
    Replace-BuildText $utils '#include <sys/time.h>' '#include <chrono>'
    Replace-BuildText $utils (@(
        '    timeval t;',
        '    gettimeofday(&t, NULL);',
        '    return t.tv_sec*1.0 + t.tv_usec/1000000.0;'
    ) -join [char]10) '    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();'
    Replace-BuildText $utils 'int getdir (string dir, vector<string> &files) {' ('#ifndef _WIN32' + [char]10 + 'int getdir (string dir, vector<string> &files) {')
    Add-Content -LiteralPath $utils -Value '#endif'

    # MSVC's OpenMP 2.0 cannot express these acquire/release operations.
    $heuristic = Join-Path $Source 'pmc_heu.cpp'
    Replace-BuildText $heuristic '    bool found_ub = false;' '    std::atomic<bool> found_ub{false};'
    Replace-BuildText $heuristic (@(
        '        bool found_ub_local = false;',
        '        #pragma omp atomic read acquire',
        '        found_ub_local = found_ub;'
    ) -join [char]10) '        bool found_ub_local = found_ub.load(std::memory_order_acquire);'
    Replace-BuildText $heuristic (@(
        '                    #pragma omp atomic write release',
        '                    found_ub = true;'
    ) -join [char]10) '                    found_ub.store(true, std::memory_order_release);'
    $content = [IO.File]::ReadAllText($heuristic)
    [IO.File]::WriteAllText($heuristic, "#include <atomic>" + [char]10 + $content)
}

if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    throw 'Launch an x64 Visual Studio Developer PowerShell before building.'
}
Get-Command cl.exe, cmake.exe, ninja.exe, git.exe, tar.exe -ErrorAction Stop | Out-Null
$Python = (Resolve-Path -LiteralPath $Python).Path
Invoke-Checked $Python @('-c', "import sys, struct; print(sys.version); assert sys.platform == 'win32' and struct.calcsize('P') == 8")

$workspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$buildDir = Join-Path $workspace ('build/native-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
Write-Host "Native build staging directory $buildDir"
Write-Host "MSVC toolset $env:VCToolsVersion"

$priorEnvironment = @{
    CUDA_HOME = $env:CUDA_HOME
    CUDA_PATH = $env:CUDA_PATH
    PATH = $env:PATH
    TORCH_CUDA_ARCH_LIST = $env:TORCH_CUDA_ARCH_LIST
    CMAKE_GENERATOR = $env:CMAKE_GENERATOR
    CMAKE_BUILD_PARALLEL_LEVEL = $env:CMAKE_BUILD_PARALLEL_LEVEL
    DISTUTILS_USE_SDK = $env:DISTUTILS_USE_SDK
    MAX_JOBS = $env:MAX_JOBS
}
try {
    $env:MAX_JOBS = [string] $Jobs
    $env:CMAKE_GENERATOR = 'Ninja'
    $env:CMAKE_BUILD_PARALLEL_LEVEL = [string] $Jobs
    $env:DISTUTILS_USE_SDK = '1'

    if ($Backend -in 'All', 'GeDi') {
        $env:CUDA_HOME = (Resolve-Path -LiteralPath $CudaToolkit).Path
        $env:CUDA_PATH = $env:CUDA_HOME
        $env:PATH = (Join-Path $env:CUDA_HOME 'bin') + [IO.Path]::PathSeparator + $env:PATH
        Invoke-Checked (Join-Path $env:CUDA_HOME 'bin/nvcc.exe') @('--version')
        Invoke-Checked $Python @('-c', "import torch; print('PyTorch', torch.__version__, 'wheel CUDA', torch.version.cuda); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())")
        if (!$CudaArchitecture) {
            $CudaArchitecture = Invoke-Checked $Python @('-c', 'import torch; print(".".join(map(str, torch.cuda.get_device_capability())))')
        }
        $env:TORCH_CUDA_ARCH_LIST = $CudaArchitecture
        Write-Host "Building PointNet++ for CUDA architecture $CudaArchitecture"

        $gedi = Join-Path $buildDir 'gedi'
        Copy-Revision $GeDiCheckout $gediRevision $gedi
        $pointnet = Join-Path $gedi 'backbones/pointnet2_ops_lib'
        $setup = Join-Path $pointnet 'setup.py'
        Replace-BuildText $setup 'os.environ["TORCH_CUDA_ARCH_LIST"] = "3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5"' ''
        Replace-BuildText $setup '"cxx": ["-O3"]' '"cxx": ["/O2", "/Zc:preprocessor"]'
        Replace-BuildText $setup '"nvcc": ["-O3",' '"nvcc": ["-Xcompiler", "/Zc:preprocessor", "-O3",'
        Replace-BuildText $setup '    packages=find_packages(),' ("    packages=find_packages()," + [char]10 + '    py_modules=["_geometry_aligner_gedi"],')
        $module = Join-Path $pointnet '_geometry_aligner_gedi.py'
        Copy-Item -LiteralPath (Join-Path $gedi 'gedi.py') -Destination $module
        Replace-BuildText $module ('import open3d.ml.torch as ml3d' + [char]10) ''
        Replace-BuildText $module 'from backbones.pointnet2_ops_lib.pointnet2_ops.pointnet2_modules import PointnetSAModule' 'from pointnet2_ops.pointnet2_modules import PointnetSAModule'
        Replace-BuildText $module '    def compute(self, pts, pcd):' ('    def compute(self, pts, pcd):' + [char]10 + '        import open3d.ml.torch as ml3d')
        Invoke-Checked $Python @('-m', 'pip', 'install', '--verbose', '--no-build-isolation', '--no-deps', '--force-reinstall', $pointnet)
        Invoke-Checked $Python @('-c', 'import torch; import pointnet2_ops._ext; from _geometry_aligner_gedi import PointNet2Feature, LRF')
    }

    if ($Backend -in 'All', 'Teaser') {
        $eigen = (Resolve-Path -LiteralPath $EigenDir).Path
        if (!(Test-Path -LiteralPath (Join-Path $eigen 'Eigen3Config.cmake'))) {
            $eigenSource = Join-Path $buildDir 'eigen'
            Copy-Revision $eigen $eigenRevision $eigenSource
            $eigenBuild = Join-Path $buildDir 'eigen-build'
            $eigenInstall = Join-Path $buildDir 'eigen-install'
            Invoke-Checked cmake @('-S', $eigenSource, '-B', $eigenBuild, '-G', 'Ninja',
                '-DBUILD_TESTING=OFF', '-DEIGEN_BUILD_DOC=OFF', '-DCMAKE_BUILD_TYPE=Release',
                '-DCMAKE_TRY_COMPILE_CONFIGURATION=Release', "-DCMAKE_INSTALL_PREFIX=$eigenInstall")
            Invoke-Checked cmake @('--install', $eigenBuild)
            $eigen = Join-Path $eigenInstall 'share/eigen3/cmake'
        }
        $teaser = Join-Path $buildDir 'teaser'
        Copy-Revision $TeaserCheckout $teaserRevision $teaser
        # MSVC's OpenMP 2.0 requires signed loop counters.
        $registration = Join-Path $teaser 'teaser/src/registration.cc'
        Replace-BuildText $registration 'for (size_t ih = 0; ih < ih_bound; ih += s)' 'for (Eigen::Index ih = 0; ih < static_cast<Eigen::Index>(ih_bound); ih += static_cast<Eigen::Index>(s))'
        Replace-BuildText $registration ('for (size_t i = 0; i < nr_centers; ++i) {' + [char]10 + '    inner_loop_f(i, 0, jh_bound, N);') ('for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(nr_centers); ++i) {' + [char]10 + '    inner_loop_f(i, 0, jh_bound, N);')
        Replace-BuildText $registration 'for (size_t i = ih_bound; i < nr_centers; ++i)' 'for (Eigen::Index i = static_cast<Eigen::Index>(ih_bound); i < static_cast<Eigen::Index>(nr_centers); ++i)'
        Replace-BuildText $registration 'for (size_t i = 0; i < N - 1; i++)' 'for (Eigen::Index i = 0; i < N - 1; i++)'
        $linalg = Join-Path $teaser 'teaser/src/linalg.h'
        Replace-BuildText $linalg 'for (size_t i = 0; i < N; ++i)' 'for (Eigen::Index i = 0; i < N; ++i)'
        Replace-BuildText $linalg 'for (size_t i = 0; i < v1.rows(); ++i)' 'for (Eigen::Index i = 0; i < v1.rows(); ++i)'
        $binding = Join-Path $teaser 'python/teaserpp_python/teaserpp_python.cc'
        Replace-BuildText $binding '      .def_readwrite("scale", &teaser::RegistrationSolution::scale)' ('      .def_readonly("valid", &teaser::RegistrationSolution::valid)' + [char]10 + '      .def_readwrite("scale", &teaser::RegistrationSolution::scale)')
        $teaserCMake = Join-Path $teaser 'teaser/CMakeLists.txt'
        Replace-BuildText $teaserCMake '    GIT_REPOSITORY https://github.com/ddiakopoulos/tinyply.git' ('    GIT_REPOSITORY https://github.com/ddiakopoulos/tinyply.git' + [char]10 + "    GIT_TAG $tinyplyRevision")
        if (!$PmcCheckout) {
            $PmcCheckout = Join-Path (Split-Path (Resolve-Path -LiteralPath $TeaserCheckout).Path) 'pmc'
        }
        $pmc = Join-Path $buildDir 'pmc'
        Copy-Revision $PmcCheckout $pmcRevision $pmc
        Set-PmcWindowsCompatibility $pmc
        $settings = @(
            "-Ccmake.define.Eigen3_DIR=$eigen",
            "-Ccmake.define.FETCHCONTENT_SOURCE_DIR_PMC=$pmc",
            '-Ccmake.define.BUILD_DOC=OFF',
            '-Ccmake.define.BUILD_TEASER_FPFH=OFF',
            '-Ccmake.define.BUILD_TESTING=OFF',
            '-Ccmake.define.CMAKE_TRY_COMPILE_CONFIGURATION=Release',
            '-Ccmake.define.CMAKE_CXX_FLAGS=/bigobj /EHsc',
            '-Ccmake.define.ENABLE_DIAGNOSTIC_PRINT=OFF',
            '-Ccmake.define.CMAKE_POLICY_DEFAULT_CMP0169=OLD',
            '-Ccmake.define.PYBIND11_FINDPYTHON=ON'
        )
        foreach ($dependency in @(
            @{ name = 'TINYPLY'; checkout = $TinyplyCheckout; revision = $tinyplyRevision },
            @{ name = 'SPECTRA'; checkout = $SpectraCheckout; revision = $spectraRevision }
        )) {
            if ($dependency.checkout) {
                $source = Join-Path $buildDir $dependency.name
                Copy-Revision $dependency.checkout $dependency.revision $source
                $settings += '-Ccmake.define.FETCHCONTENT_SOURCE_DIR_{0}={1}' -f $dependency.name, $source
            }
        }
        Invoke-Checked $Python (@('-m', 'pip', 'install', '--verbose', '--no-build-isolation', '--no-deps',
            '--force-reinstall', $teaser) + $settings)
        Invoke-Checked $Python @('-c', 'import teaserpp_python; assert hasattr(teaserpp_python.RegistrationSolution, "valid")')
    }
} finally {
    foreach ($entry in $priorEnvironment.GetEnumerator()) {
        [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
    }
}
