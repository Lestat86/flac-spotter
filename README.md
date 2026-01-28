# FlacSpotter

Rileva i file FLAC "falsi" - ovvero file che sono stati convertiti da sorgenti lossy (MP3, AAC, etc.) invece che rippati direttamente da CD o altre fonti lossless.

## Come funziona

Quando un file audio viene compresso con un codec lossy (MP3, AAC, OGG, etc.), l'encoder applica un filtro passa-basso che rimuove le frequenze alte per risparmiare spazio. Questo taglio è permanente e rimane visibile anche se il file viene successivamente convertito in FLAC.

FlacSpotter analizza lo spettro di frequenza dei file FLAC e rileva questi tagli caratteristici:

| Sorgente originale | Cutoff frequenza |
|--------------------|------------------|
| MP3 128 kbps | ~16 kHz |
| MP3 192 kbps | ~18 kHz |
| MP3 256 kbps | ~19-20 kHz |
| MP3 320 kbps / V0 | ~20-20.5 kHz |
| **Lossless autentico** | **~22 kHz** (nessun taglio) |

## Installazione

### Requisiti

- Python 3.10+
- FFmpeg (per decodifica audio)
- NumPy

### Setup

```bash
# Clona il repository
git clone <repo-url>
cd flacspotter

# Installa le dipendenze
pip install -r requirements.txt

# Oppure su Arch/Manjaro
sudo pacman -S python-numpy ffmpeg
```

## Uso

### Scansione base

```bash
# Scansiona una directory (ricorsivamente)
python flacspotter.py ~/Music

# Scansiona un singolo file
python flacspotter.py album.flac

# Scansiona senza ricorsione (solo directory corrente)
python flacspotter.py ./albums --no-recursive
```

### Output JSON

```bash
python flacspotter.py ~/Music --json > report.json
```

### Report HTML interattivo

```bash
python flacspotter.py ~/Music --html report.html
```

Genera un report HTML con:
- Statistiche riassuntive
- Tabella interattiva con tutti i risultati
- Filtri per verdict (Authentic, Suspicious, Fake)
- Ricerca per nome file
- Ordinamento per colonne

### Filtrare i risultati

```bash
# Mostra solo i file fake
python flacspotter.py ~/Music --only fake

# Mostra solo i sospetti
python flacspotter.py ~/Music --only suspicious

# Mostra solo gli autentici
python flacspotter.py ~/Music --only authentic
```

### Altre opzioni

```bash
# Disabilita i colori (utile per logging)
python flacspotter.py ~/Music --no-color

# Combina opzioni
python flacspotter.py ~/Music --only fake --html fakes.html
```

## Interpretazione dei verdetti

| Verdict | Significato |
|---------|-------------|
| **AUTHENTIC** | Frequenze estese fino al limite di Nyquist (~22 kHz per 44.1kHz). Probabilmente lossless genuino. |
| **SUSPICIOUS** | Cutoff tra 19-21 kHz. Potrebbe essere un MP3 ad alto bitrate (320 kbps / V0) convertito in FLAC. |
| **FAKE** | Cutoff netto sotto i 19 kHz. Quasi certamente convertito da una sorgente lossy. |
| **ERROR** | Impossibile analizzare il file (corrotto, troppo corto, etc.) |

## Esempio output

```
$ python flacspotter.py ~/Music/Album

Analyzing 12 file(s)...

AUTHENTIC  | cutoff:  22.1 kHz | 44100Hz/16bit | 01 - Track One.flac
AUTHENTIC  | cutoff:  22.0 kHz | 44100Hz/16bit | 02 - Track Two.flac
SUSPICIOUS | cutoff:  19.8 kHz | 44100Hz/16bit | 03 - Track Three.flac
FAKE       | cutoff:  16.2 kHz | 44100Hz/16bit | 04 - Track Four.flac

============================================================
Summary: 12 files analyzed
  Authentic:  10
  Suspicious: 1
  Fake:       1
```

## Limitazioni

- **Non è infallibile**: alcune registrazioni vecchie o acustiche potrebbero naturalmente non avere frequenze alte, risultando in falsi positivi.
- **AAC ad alto bitrate**: i file convertiti da AAC ad alto bitrate sono più difficili da rilevare rispetto a MP3.
- **Produzione con lossy**: alcuni CD commerciali contengono tracce prodotte con sample MP3 - questi verranno rilevati come fake anche se il CD è originale.
- **L'unica certezza** è rippare personalmente da CD o acquistare da fonti affidabili (Bandcamp, Qobuz, etc.).

## Come funziona tecnicamente

1. **Decodifica**: usa FFmpeg per decodificare segmenti del file FLAC in PCM
2. **FFT**: applica la Fast Fourier Transform per ottenere lo spettro di frequenza
3. **Analisi bande**: divide lo spettro in bande da 500 Hz e calcola l'energia media di ciascuna
4. **Rilevamento cutoff**: cerca cali significativi di energia tra bande adiacenti
5. **Classificazione**: confronta il cutoff rilevato con le soglie note dei vari codec

## License

MIT
