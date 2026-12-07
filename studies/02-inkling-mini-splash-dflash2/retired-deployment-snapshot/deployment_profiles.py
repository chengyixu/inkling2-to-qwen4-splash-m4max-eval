"""Local Inkling 2 Mini Uncensored serving profile (Inco Splash 1.7.3 + DFlash 2)."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    lab: Path
    key: str = 'uncensored'
    kind: str = 'text'
    name: str = 'Inkling 2 Mini Uncensored'
    api_id: str = 'inkling-mini-uncensored'
    magpie_provider: str = 'inkling-local'
    source_repo: str = 'AtomicChat/Inkling-2-Mini-Uncensored-GGUF'
    source_revision: str = '8da1bfa3bfd1a7c5f2533f4b758f2400047d980c'
    draft_repo: str = 'incoai/Inkling-2-Mini-DFlash2'
    port: int = 7871
    context_window: int = 262144
    default_thinking: str = 'off'
    backend: str = 'splash'
    splash_version: str = '1.7.3'
    idle_release: str = '10m'
    max_cache_disk: str = '8G'

    @property
    def accel_root(self):
        return self.lab / 'research/inkling-mini-accel'

    @property
    def splash_dir(self):
        return self.accel_root / f'runtime/splash-{self.splash_version}'

    @property
    def executable(self):
        return self.splash_dir / 'python/bin/python3'

    @property
    def engine(self):
        return self.splash_dir / 'engine/splash'

    @property
    def assembly(self):
        return self.accel_root / 'splash-models/.selections/inkling-mini-uncensored-direct'

    @property
    def draft(self):
        return self.accel_root / 'draft/incoai--Inkling-2-Mini-DFlash2/model.safetensors'

    @property
    def target(self):
        return self.lab / 'candidates/inkling-mini-atomic-q4/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf'

    @property
    def projector(self):
        return self.target.with_name('mmproj-Inkling-2-Mini-Uncensored-F16.gguf')

    @property
    def credential_file(self):
        return self.lab / 'deployment-state/api-key'

    @property
    def prefix_cache_dir(self):
        return self.lab / 'deployment-state/splash-prefix-cache'

    @property
    def required_paths(self):
        return (
            self.executable,
            self.engine,
            self.assembly,
            self.assembly / 'model.json',
            self.target,
            self.projector,
            self.draft,
        )


def profiles(home: Path | None = None):
    p = Profile((home or Path.home()) / 'Models/real-agent-lab')
    return {p.key: p}


def server_options(profile: Profile):
    return [
        '--host', '127.0.0.1',
        '--port', str(profile.port),
        '--served-model-name', profile.api_id,
        '--announce-served-name',
        '--no-webui',
    ]


def inference_options(profile: Profile, *, cache_dir: Path | None = None):
    return [
        '--max-context', str(profile.context_window),
        '--max-concurrent-requests', '1',
        '--verify-rows', 'auto',
        '--idle-release', profile.idle_release,
        '--max-cache-disk', profile.max_cache_disk,
        '--persistent-cache',
        '--cache-dir', str(cache_dir or profile.prefix_cache_dir),
    ]


def command(profile: Profile, *, cache_dir: Path | None = None):
    return [
        str(profile.executable), '-m', 'server.server',
        str(profile.assembly),
        '--model', profile.source_repo,
        '--binary', str(profile.engine),
        *server_options(profile),
        *inference_options(profile, cache_dir=cache_dir),
    ]


def pi_payload(profile: Profile, credential: str):
    return {
        'name': profile.name, 'api': 'openai-completions', 'apiKey': credential,
        'baseUrl': f'http://127.0.0.1:{profile.port}/v1',
        'compat': {'supportsDeveloperRole': False, 'supportsReasoningEffort': True},
        'models': [{
            'id': profile.api_id, 'name': profile.name, 'reasoning': True,
            'input': ['text', 'image'], 'contextWindow': profile.context_window,
            'maxTokens': 4096, 'cost': dict(input=0, output=0, cacheRead=0, cacheWrite=0),
            'thinkingLevelMap': dict(
                off='none', minimal='minimal', low='low', medium='medium',
                high='high', xhigh='xhigh', max='max',
            ),
        }],
    }
