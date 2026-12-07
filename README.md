# BTC AI Quant Analyzer

Bot de analisis cuantitativo para cripto con Streamlit, Binance, DeepSeek, Hyblock y alertas Telegram.

## 1) Configuracion local

1. Crear entorno virtual e instalar dependencias:
   - `pip install streamlit openai requests pandas numpy plotly`
2. Copiar plantilla de secretos:
   - Copia `.streamlit/secrets.toml.example` a `.streamlit/secrets.toml`
3. Completar tus claves en `.streamlit/secrets.toml`.

## 2) Ejecutar

`python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501`

## 3) Seguridad

- No subas claves al repositorio.
- `.streamlit/secrets.toml` ya esta ignorado por `.gitignore`.
- Si alguna clave se expuso antes, regenerala en el proveedor.

## 4) Subir a GitHub (nuevo repo)

```bash
git init
git add .
git commit -m "Initial commit: BTC AI Quant Analyzer"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/TU_REPO.git
git push -u origin main
```
