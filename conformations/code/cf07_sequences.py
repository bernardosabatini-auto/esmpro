"""cf07: canonical UniProt sequences for every accession with two or more PDB entries, any species.

Needed because the cross-species extension breaks the one property that made the human sweep cheap. Within
one accession SIFTS gives the residue correspondence outright; between a human protein and its mouse
orthologue it does not, because they are different sequences. So orthologue groups have to be aligned, and
alignment needs sequences.

Batched lookups against the UniProt REST `accessions` endpoint, written incrementally so the job is
restartable: an accession already present in the output is skipped.

NOT the `stream` endpoint with `accession:A OR accession:B ...`. That is capped at **100 OR conditions**,
and the first version of this script used 150, so every single request returned HTTP 400 and the retry
loop reported it as a generic failure -- 36,151 of 36,228 accessions came back "obsolete or demerged"
when almost all of them exist. The lesson, and why the error path below prints the status and body:
a retry loop that treats 4xx like a timeout turns a one-line bug into a plausible-looking empty result.

`accessions` takes 1000 per request and answers in ~4 s, so the whole set is minutes. A batch containing
an accession UniProt no longer knows fails as a whole, so a failed batch is bisected down to the
individual culprits rather than discarded.
"""
import os, sys, time, gzip, argparse, urllib.parse, urllib.request

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
WORK = f"{PROJ}/work"
URL = "https://rest.uniprot.org/uniprotkb/accessions"
CHUNK = 500          # the endpoint allows 1000; 500 keeps a bisect cheap and the URL short
PAUSE = 0.34         # be a polite client: ~3 requests/s


def read_fasta_names(path):
    got = set()
    if not os.path.exists(path):
        return got
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                p = line[1:].split("|")
                got.add(p[1] if len(p) > 2 else line[1:].split()[0])
    return got


def _get(accs, tries=4):
    """One request. Returns (text, None) or (None, reason). A 4xx is NOT retried: it is our bug or a
    dead accession, and retrying it four times only hides which."""
    url = f"{URL}?{urllib.parse.urlencode({'accessions': ','.join(accs), 'format': 'fasta'})}"
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return r.read().decode(), None
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode()[:200].replace("\n", " ")
            except Exception:
                pass
            if 400 <= e.code < 500:
                return None, f"HTTP {e.code}: {body}"
            if k == tries - 1:
                return None, f"HTTP {e.code} after {tries} tries: {body}"
        except Exception as e:
            if k == tries - 1:
                return None, f"{type(e).__name__}: {e}"
        time.sleep(2 ** k)
    return None, "exhausted"


def fetch(accs, depth=0):
    """Fetch a batch, bisecting on failure so one dead accession costs one accession, not the batch."""
    txt, err = _get(accs)
    if txt is not None:
        return txt, []
    if len(accs) == 1:
        return "", list(accs)
    if depth == 0:
        print(f"    batch of {len(accs)} failed ({err}); bisecting", flush=True)
    mid = len(accs) // 2
    ta, da = fetch(accs[:mid], depth + 1)
    time.sleep(PAUSE)
    tb, db = fetch(accs[mid:], depth + 1)
    return ta + tb, da + db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accessions", default=f"{WORK}/accessions_all_species.txt")
    ap.add_argument("--out", default=f"{WORK}/all_species.fasta")
    a = ap.parse_args()

    want = [x.strip() for x in open(a.accessions) if x.strip()]
    have = read_fasta_names(a.out)
    todo = [x for x in want if x not in have]
    print(f"{len(want)} accessions wanted, {len(have)} already in {a.out}, {len(todo)} to fetch", flush=True)

    t0, dead = time.time(), []
    with open(a.out, "a") as out:
        for i in range(0, len(todo), CHUNK):
            block = todo[i:i + CHUNK]
            txt, bad = fetch(block)
            dead += bad
            if txt:
                out.write(txt)
                out.flush()
            if (i // CHUNK) % 10 == 0:
                done = i + len(block)
                rate = done / max(time.time() - t0, 1e-9)
                print(f"  {done}/{len(todo)}  {rate:.0f} acc/s  "
                      f"eta {(len(todo)-done)/max(rate,1e-9)/60:.0f} min  dead so far {len(dead)}",
                      flush=True)
            time.sleep(PAUSE)

    got = read_fasta_names(a.out)
    missing = [x for x in want if x not in got]
    frac = len(missing) / max(len(want), 1)
    print(f"done: {len(got)} sequences; {len(missing)} of {len(want)} accessions returned nothing "
          f"({frac:.1%}); {len(dead)} refused individually", flush=True)
    if missing:
        open(f"{WORK}/accessions_missing_seq.txt", "w").write("\n".join(missing) + "\n")
    # A few percent dead is normal attrition. A fifth is a bug in this script, not in UniProt, and that
    # is exactly what the 100-OR-condition cap looked like. Fail loudly instead of writing a short file.
    if frac > 0.20:
        print(f"FAIL: {frac:.1%} of accessions returned nothing. That is too many to be attrition -- "
              f"check the endpoint and the batch limits before trusting this FASTA.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
