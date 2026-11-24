# tests

| Carpeta                | Propósito                                                                  |
| ---------------------- | -------------------------------------------------------------------------- |
| `unit/ingestion/`      | Pipeline de ingesta: seguridad, hashes, HTTP, ZIP, imágenes, manifiesto, catálogo, configuración, fuentes, CLI y extremo a extremo con dobles en memoria |
| `unit/infra/`          | Política de seguridad de las plantillas Bicep (análisis estático del texto) |
| `integration/`         | Pruebas que combinan componentes o usan servicios (Azure, Roboflow)        |

**Estado:** hay pruebas unitarias del pipeline de ingesta y de la política de
infraestructura. No hay aún pruebas de integración contra Azure porque no hay
recursos desplegados.

## Ejecutar

Con el entorno virtual activo y las dependencias de desarrollo instaladas
(`pip install -e ".[dev]"`; ver [docs/development/README.md](../docs/development/README.md)):

```powershell
pytest
pytest tests/unit/ingestion -q
```

`tests/unit/ingestion/fakes.py` contiene los dobles (destino en memoria,
sesión HTTP falsa y constructores de datos).

## Lineamientos

- Las pruebas unitarias no deben requerir credenciales ni acceso a la red, y
  tampoco crean archivos locales (varias lo comprueban explícitamente).
- Las pruebas de integración que usen servicios reales deben leer su
  configuración desde variables de entorno (ver `.env.example`) y omitirse si
  no están definidas.
- No incluyas datasets ni imágenes reales en el repositorio; usa datos
  sintéticos mínimos generados en la propia prueba.
