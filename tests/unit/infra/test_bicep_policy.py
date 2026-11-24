"""Pruebas estaticas de politica sobre las plantillas Bicep (no necesitan Azure ni la CLI).

Verifican las decisiones de seguridad aprobadas: Storage sin claves ni acceso publico,
firewall en Deny con regla de VNet, privilegio minimo, sin Foundry/Azure ML en esta fase
y sin secretos ni identificadores personales en los archivos versionados.
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path

import pytest

from invoice_agent.ingestion.config import DEFAULT_MAX_BYTES_PER_DATASET, DEFAULT_MAX_FILE_BYTES

BICEP = Path(__file__).resolve().parents[3] / "infra" / "bicep"
MODULES = BICEP / "modules"
ALL_FILES = sorted(
    [BICEP / "main.bicep", *MODULES.glob("*.bicep"), BICEP / "environments/dev/main.bicepparam"]
)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _code(path: Path) -> str:
    """Contenido sin comentarios (los comentarios pueden mencionar lo prohibido a proposito)."""
    text = re.sub(r"/\*.*?\*/", "", _text(path), flags=re.DOTALL)
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


STORAGE = _code(MODULES / "storage.bicep")
MAIN = _code(BICEP / "main.bicep")
RBAC_DATA = _code(MODULES / "rbac-data.bicep")
RBAC_RUNTIME = _code(MODULES / "rbac-runtime.bicep")
CONTAINER_APPS = _code(MODULES / "container-apps.bicep")


def test_expected_modules_exist() -> None:
    names = {p.name for p in MODULES.glob("*.bicep")}
    assert names == {
        "budget.bicep",
        "container-apps.bicep",
        "identity.bicep",
        "keyvault.bicep",
        "monitoring.bicep",
        "network.bicep",
        "rbac-data.bicep",
        "rbac-runtime.bicep",
        "registry.bicep",
        "storage.bicep",
    }


@pytest.mark.parametrize(
    "needle",
    [
        "allowSharedKeyAccess: false",
        "supportsHttpsTrafficOnly: true",
        "minimumTlsVersion: 'TLS1_2'",
        "allowBlobPublicAccess: false",
        "defaultToOAuthAuthentication: true",
        "defaultAction: 'Deny'",
        "bypass: 'AzureServices'",
        "virtualNetworkRules",
        "publicAccess: 'None'",
    ],
)
def test_storage_hardening_properties(needle: str) -> None:
    assert needle in STORAGE


def test_storage_firewall_uses_vnet_rule_not_the_container_apps_outbound_ip() -> None:
    forbidden = ("outboundIpAddresses", "staticIp", "outboundIpAddress", "infrastructureSubnet.ip")
    for path in ALL_FILES:
        code = _code(path)
        assert not any(token in code for token in forbidden), path.name
    assert "allowedAdminIps" in STORAGE  # ipRules solo desde IPs administrativas explicitas
    assert "Microsoft.Storage" in _code(MODULES / "network.bicep")  # Service Endpoint
    assert "Microsoft.App/environments" in _code(MODULES / "network.bicep")  # delegacion


def test_five_containers_and_immutability_scoped_to_sources_of_truth() -> None:
    for name in ("raw", "curated", "annotations", "benchmark", "artifacts"):
        assert f"'{name}'" in MAIN
    immutable = re.search(r"var immutableContainerNames = \[(.*?)\]", MAIN, re.DOTALL)
    assert immutable and set(re.findall(r"'(\w+)'", immutable.group(1))) == {"raw", "benchmark"}
    assert "immutabilityPolicies" in STORAGE
    # La politica queda DESBLOQUEADA: bloquearla (irreversible) es una accion manual aparte.
    assert "allowProtectedAppendWrites: false" in STORAGE
    assert "locked" not in STORAGE.lower().replace("unlocked", "")


def test_ingestion_identity_cannot_write_to_benchmark() -> None:
    writable = re.search(r"var ingestionWritableContainers = \[(.*?)\]", MAIN, re.DOTALL)
    assert writable
    assert set(re.findall(r"'(\w+)'", writable.group(1))) == {
        "raw",
        "curated",
        "annotations",
        "artifacts",
    }
    assert "benchmark" not in RBAC_DATA


def test_only_least_privilege_built_in_roles_are_used() -> None:
    forbidden_roles = {
        "8e3af657-a8ff-443c-a75c-2fe8c4bcb635": "Owner",
        "b24988ac-6180-42a0-ab88-20f7382dd24c": "Contributor",
        "18d7d88d-d35e-4fb5-a5c3-7773c20a72d9": "User Access Administrator",
        "17d1049b-9a84-46fb-8f53-869881c3d3ab": "Storage Account Contributor",
        "81a9662b-bebf-436f-a333-f67b29880f12": "Storage Account Key Operator",
    }
    for path in ALL_FILES:
        text = _text(path)
        for role_id, role_name in forbidden_roles.items():
            assert role_id not in text, f"{role_name} en {path.name}"
    assert "ba92f5b4-2d11-453d-a403-e96b0029c9fe" in RBAC_DATA  # Storage Blob Data Contributor
    assert "7f951dda-4ed3-4680-a7ca-43fe172d538d" in RBAC_RUNTIME  # AcrPull
    assert "4633458b-17de-408a-b874-0521c86d9bf5" in RBAC_RUNTIME  # Key Vault Secrets User


def test_role_assignments_are_scoped_below_the_subscription_and_resource_group() -> None:
    assert "scope: containers[" in RBAC_DATA
    assert "scope: registry" in RBAC_RUNTIME
    assert "scope: secrets[" in RBAC_RUNTIME or "scope: secret" in RBAC_RUNTIME


@pytest.mark.parametrize("path", ALL_FILES, ids=lambda p: p.name)
def test_no_key_extraction_or_secret_outputs(path: Path) -> None:
    code = _code(path)
    for token in ("listKeys", "listAccountSas", "listServiceSas", "listCredentials", "listSecrets"):
        assert token not in code, token
    assert not re.search(
        r"@secure\(\)\s*\n\s*param\s+\w+\s+\w+\s*=\s*'[^']+'", code
    )  # sin defaults


def test_no_foundry_or_azure_ml_resources_in_this_phase() -> None:
    for path in ALL_FILES:
        code = _code(path)
        for token in (
            "Microsoft.MachineLearningServices",
            "Microsoft.CognitiveServices",
            "Microsoft.Databricks",
            "Microsoft.Sql",
            "Microsoft.DocumentDB",
        ):
            assert token not in code, f"{token} en {path.name}"


def test_runtime_is_a_manual_job_with_managed_identity_and_no_shared_keys() -> None:
    assert "Microsoft.App/jobs" in CONTAINER_APPS
    assert "triggerType: 'Manual'" in CONTAINER_APPS
    assert "UserAssigned" in CONTAINER_APPS
    assert "replicaRetryLimit: 0" in CONTAINER_APPS
    assert "keyVaultUrl" in CONTAINER_APPS  # los secretos se resuelven por referencia a Key Vault
    # El modo NO se define en el job: el Dockerfile ya trae `CMD ["selfcheck"]` y un `INGEST_MODE`
    # aqui seria letra muerta (el subcomando siempre gana). `plan`/`ingest` se piden con `--args`.
    assert "INGEST_MODE" not in CONTAINER_APPS
    assert "allowSharedKeyAccess: true" not in STORAGE
    assert "adminUserEnabled: false" in _code(MODULES / "registry.bicep")
    assert "enableRbacAuthorization: true" in _code(MODULES / "keyvault.bicep")
    assert "listKeys" not in CONTAINER_APPS and "sharedKey" not in CONTAINER_APPS.lower()


def test_runtime_never_receives_storage_credentials_via_environment() -> None:
    for token in ("AZURE_STORAGE_KEY", "AZURE_STORAGE_CONNECTION_STRING", "SAS"):
        assert token not in CONTAINER_APPS, token
    assert "'AZURE_CLIENT_ID'" in CONTAINER_APPS  # identidad administrada, no claves


def test_registry_is_basic_sku_without_admin_user_and_without_anonymous_pull_property() -> None:
    registry = _code(MODULES / "registry.bicep")
    assert re.search(r"sku:\s*\{\s*name:\s*'Basic'\s*\}", registry)
    assert "adminUserEnabled: false" in registry
    # En SKU Basic el pull anonimo esta deshabilitado por diseno y no es configurable
    # (la propiedad solo existe en Standard/Premium): no debe declararse.
    assert "anonymousPullEnabled" not in registry
    assert "'Standard'" not in registry and "'Premium'" not in registry


def test_container_apps_subnet_is_a_24_inside_the_vnet() -> None:
    param = _text(BICEP / "environments/dev/main.bicepparam")
    subnet = re.search(r"param acaSubnetPrefix = '([^']+)'", param)
    vnet = re.search(r"param vnetAddressPrefix = '([^']+)'", param)
    assert subnet and vnet
    network, parent = ipaddress.ip_network(subnet.group(1)), ipaddress.ip_network(vnet.group(1))
    assert network.prefixlen == 24  # /27 es el minimo, pero la subnet no se puede redimensionar
    assert network.subnet_of(parent)
    assert "param acaSubnetPrefix string = '10.40.0.0/24'" in MAIN


def test_job_default_execution_is_the_safe_selfcheck_and_not_overridden_in_bicep() -> None:
    dockerfile = _text(BICEP.parents[1] / "Dockerfile")
    entrypoint = r'^ENTRYPOINT \["python", "-m", "invoice_agent\.ingestion"\]$'
    assert re.search(entrypoint, dockerfile, re.M)
    assert re.search(r'^CMD \["selfcheck"\]$', dockerfile, re.M)
    # Bicep no fija `command`/`args`: la ejecucion por defecto es el CMD de la imagen (selfcheck).
    assert not re.search(r"^\s*(command|args)\s*:", CONTAINER_APPS, re.M)
    # `plan` e `ingest` se piden de forma explicita al iniciar el job, y asi esta documentado.
    readme = _text(BICEP / "README.md")
    for needle in ("az containerapp job start", "--args plan", "INGEST_DATASET_ID"):
        assert needle in readme, needle
    pipeline_doc = _text(BICEP.parents[1] / "data" / "pipelines" / "README.md")
    assert "selfcheck" in pipeline_doc and "--args" in pipeline_doc


def test_dataset_size_cap_is_12_gib_everywhere_and_per_file_cap_stays_at_1_gib() -> None:
    twelve_gib, one_gib = str(12 * 1024**3), str(1024**3)
    assert twelve_gib == "12884901888" and one_gib == "1073741824"
    param = _code(BICEP / "environments/dev/main.bicepparam")
    assert f"param maxBytesPerDataset string = '{twelve_gib}'" in MAIN
    assert f"param maxFileBytes string = '{one_gib}'" in MAIN
    assert f"param maxBytesPerDataset = '{twelve_gib}'" in param
    assert f"param maxFileBytes = '{one_gib}'" in param
    assert "5368709120" not in MAIN + param  # el tope anterior (5 GiB) ya no aparece
    # el codigo Python y la plantilla deben coincidir
    assert str(DEFAULT_MAX_BYTES_PER_DATASET) == twelve_gib
    assert str(DEFAULT_MAX_FILE_BYTES) == one_gib


def test_image_tag_is_proposed_as_0_3_0_with_no_digest_until_it_is_published() -> None:
    # 0.3.0 lleva el catalogo con los SHA fijados (el catalogo va DENTRO de la imagen)
    param = _text(BICEP / "environments/dev/main.bicepparam")
    assert "param ingestionImageTag = '0.3.0'" in param
    assert "param ingestionImageDigest = ''" in param  # se fija tras la publicacion aprobada
    assert "param ingestionImageTag string = '0.3.0'" in MAIN
    assert "param ingestionImageDigest string = ''" in MAIN
    assert not re.search(r"sha256:[0-9a-f]{64}", param)  # ningun digest versionado


def test_development_defaults_match_the_approved_design() -> None:
    param = _text(BICEP / "environments/dev/main.bicepparam")
    assert "param location = 'northcentralus'" in param
    assert "param resourceGroupName = 'rg-invoice-agent-dev'" in param
    assert "param keyVaultSoftDeleteDays = 7" in param
    assert "param keyVaultPurgeProtection = false" in param
    assert "param deploymentStage = 1" in param  # por defecto solo la fundacion
    assert "param deployBudget = false" in param


@pytest.mark.parametrize("path", ALL_FILES, ids=lambda p: p.name)
def test_versioned_files_hold_no_emails_secrets_or_personal_guids(path: Path) -> None:
    text = _text(path)
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text), "correo electronico versionado"
    assert not re.search(r"(?i)(password|secret|api[_-]?key|token)\s*[:=]\s*'[^']{6,}'", text)
    assert not re.search(r"(?i)DefaultEndpointsProtocol|AccountKey=|sig=", text)
    # los GUID versionados solo pueden ser identificadores publicos de roles integrados
    public_role_ids = {
        "2a2b9908-6ea1-4ae2-8e65-a410df84e7d1",
        "ba92f5b4-2d11-453d-a403-e96b0029c9fe",
        "7f951dda-4ed3-4680-a7ca-43fe172d538d",
        "4633458b-17de-408a-b874-0521c86d9bf5",
    }
    guids = set(re.findall(r"\b[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\b", text))
    assert {g.lower() for g in guids} <= public_role_ids


def test_budget_contacts_and_principals_are_left_to_local_params() -> None:
    param = _text(BICEP / "environments/dev/main.bicepparam")
    assert "param budgetContactEmails = []" in param
    assert "param allowedAdminIps = []" in param
    assert "main.local.bicepparam" in param
