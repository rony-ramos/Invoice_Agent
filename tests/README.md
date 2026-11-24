# tests

| Carpeta         | Propósito                                                          |
| --------------- | ------------------------------------------------------------------ |
| `unit/`         | Pruebas rápidas y aisladas, sin red ni servicios externos          |
| `integration/`  | Pruebas que combinan componentes o usan servicios (Azure, Roboflow) |

**Estado:** aún no hay pruebas porque todavía no hay lógica funcional.

## Ejecutar

Con el entorno virtual activo y las dependencias de desarrollo instaladas
(ver [docs/development/README.md](../docs/development/README.md)):

```powershell
pytest
```

Mientras no existan pruebas, Pytest termina con el código 5 ("no tests
collected"); es esperado.

## Lineamientos

- Las pruebas unitarias no deben requerir credenciales ni acceso a la red.
- Las pruebas de integración que usen servicios reales deben leer su
  configuración desde variables de entorno (ver `.env.example`) y omitirse si
  no están definidas.
- No incluyas datasets ni imágenes reales en el repositorio; usa datos
  sintéticos mínimos generados en la propia prueba.
