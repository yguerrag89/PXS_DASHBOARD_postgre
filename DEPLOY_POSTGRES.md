# Despliegue en Streamlit Community Cloud con PostgreSQL nuevo

## 1. No subas la base local a GitHub
Agrega `data/app.db` al `.gitignore`.

## 2. Crea una base PostgreSQL vacía
La app ya puede inicializar el esquema desde cero cuando detecta `DATABASE_URL` o un secret equivalente.

## 3. Configura el secret en Streamlit Cloud
En `App settings > Secrets` pega algo como:

```toml
[connections.wms_db]
url = "postgresql://USUARIO:PASSWORD@HOST:5432/DBNAME"
```

## 4. Sube solo el código a GitHub
Puedes volver a cargar el programa semanal y los cortes PXS desde la app. No es necesario migrar desde SQLite.

## 5. Dependencias
`requirements.txt` ya incluye `psycopg2-binary` para PostgreSQL.

## 6. Punto de entrada
Configura como archivo principal `PXS_DASHBOARD/app.py` si mantienes esta carpeta dentro del repo.

## 7. Primera carga
Al iniciar la app en Cloud:
- la base PostgreSQL se inicializa automáticamente
- entra a `Carga`
- vuelve a subir programa semanal y cortes PXS
