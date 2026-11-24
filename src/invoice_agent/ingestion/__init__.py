"""Pipeline de ingestion de datasets de Invoice Agent.

ESTADO: preparado, NO ejecutado. Esta pensado para correr unicamente como
Azure Container Apps Job (descarga directa en Azure, con Managed Identity), nunca
en la estacion local. Principios de diseno:

* Fail-closed: sin claves, SAS ni cadenas de conexion de Storage; solo Entra ID.
* Streaming directo a Blob: ningun archivo de datos toca el disco local.
* Todo lo externo (metadatos, README, nombres de archivo) es dato no confiable.
* Originales inmutables (`overwrite=False`); las transformaciones generan
  derivados trazables en otros contenedores.
"""

PIPELINE_VERSION = "0.1.0"

__all__ = ["PIPELINE_VERSION"]
