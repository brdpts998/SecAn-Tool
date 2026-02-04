# SecAn-Tool
1) Download e pulizia di dati finanziari 2) Forecast performance finanziaria 3) Valuation

## Esecuzione

Installare le dipendenze:

```bash
pip install -r requirements.txt
```

Eseguire lo script con un ticker:

```bash
python main.py AAPL
```

Esempio con ipotesi esplicite:

```bash
python main.py AAPL \
  --wacc 0.09 \
  --terminal-growth 0.025 \
  --growth-rates 0.05 0.04 0.03 0.03 0.03 \
  --operating-margin 0.20 \
  --fcf-margin 0.15
```

Lo script stampa:
- serie storiche normalizzate (base 100)
- valore intrinseco per azione
- tabella di sensitività (WACC x crescita terminale)
