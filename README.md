# Token Tax 📊

A small static tokenizer comparison for multilingual text and localized code samples.

## ✨ Features

- 🌍 Compares token density across 12 languages
- 🧮 Uses OpenAI `o200k_base` tokenization
- 🧾 Includes three passage sets: prose, TypeScript, and Python
- 🎨 Shows colored token chunks with token ID tooltips
- 📈 Sorts charts by tokens per 100 characters
- 📦 Ships as a single static HTML file

## 🚀 Live Site

GitHub Pages deploys from `main`:

`https://okasi.github.io/token-tax/`

## 🛠️ Local Build

```bash
npm run build
```

This copies `outputs/token-tax.html` to:

- `dist/index.html`
- `dist/token-tax.html`

## 🧪 Local Preview

```bash
python3 -m http.server 8787 --bind 127.0.0.1 -d outputs
```

Then open:

`http://127.0.0.1:8787/token-tax.html`

## 🤖 Deployment

GitHub Actions uses Node.js 24 and deploys the built `dist/` directory to GitHub Pages on every push to `main`.
