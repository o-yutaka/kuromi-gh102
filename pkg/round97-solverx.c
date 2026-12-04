/*
 * Round 55 — SOLVERX: constructive beam-search completion solver for
 * free-alphabet Gromark (Bean mechanism, two mixed alphabets).
 *
 * Job file (argv[1]): KEY=VALUE lines:
 *   CT=97 letters        CRIBPOS=21,22,...   CRIBPT=letters (aligned)
 *   VARIANT=V1|V2        BASE=8|10           PRIMER=digit string
 *   DIGITS=97 digit chars (optional; round 97: explicit keystream,
 *                            overrides the PRIMER-generated stream)
 *   TRUEPT=97 letters (optional; enables accuracy reporting)
 *   TRUEPA=/TRUECA= alphabet sequences (optional; truth-shadow debug)
 *   BEAM1=30000 BEAM2=4000  (phase widths: up to last component move /
 *                            free-letter tail)
 *   MU=-6.0 MU3=-3.9 MU2=-3.1 TRIW=0.7 BIW=0.6 G2W=0.3 POLISH=1
 * LM tables: round55-lm.bin (float32 tetra|tri|bi), path in argv[2]
 * or ./round55-lm.bin. Memory-mapped read-only (shared across procs).
 *
 * Search: one beam over a unified move list — component placements
 * (macro moves) interleaved with free-letter assignments by impact;
 * the largest component is placed first at offset 0 (global-shift
 * anchor). Partial-state score = expected-value (soft-decision)
 * tetragram mean + weighted trigram, adjacent-bigram and distance-2
 * bigram expectation terms: every window contributes the expected
 * LM log-probability of its completions under the corpus unigram
 * model given its determined letters (exact LM value once fully
 * determined). MU/MU3/MU2 job keys are accepted for compatibility
 * but unused. Deterministic: no RNG anywhere.
 *
 * Output: one RESULT line.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define N 97
#define MOD26(x) (((x) % 26 + 26) % 26)

static float *TETRA, *TRI, *BI;
static float *ET1, *ET2, *ET3, *ER1, *ER2, *EB1;
static float E0T, E0R, E0B;
static int ct[N], kk[N], crib_pt[N], is_crib[N];
static int win_nc[94], n_win_nc;
static int pos_of_c[26][N], cnt_c[26];
static int win_of[N][4], tri_of[N][3];

/* ---- constraint graph (round32 potentials) ---- */
static int pot[52], comp_nodes[52][52], comp_nn[52], ncomp;
static int comp_pa[52][26], comp_pa_pot[52][26], comp_npa[52];
static int comp_ca[52][26], comp_ca_pot[52][26], comp_nca[52];
static int comp_order[52];
static int involved_pa[26], involved_ca[26];
static int free_pa[26], n_free_pa, free_ca[26], n_free_ca;

typedef struct {
    int8_t iaPA[26], iaCA[26], invPA[26], invCA[26];
    int8_t P[N], need[N];
    float esum_t, esum_r, esum_b, esum_g;
    float score;
} State;

static double MU = -6.0, MU3 = -3.9, MU2 = -3.1;
static double TRIW = 0.7, BIW = 0.6, G2W = 0.3;
static int BEAM1 = 30000, BEAM2 = 4000, POLISH = 1;
static double EPSBAND = 0.06;
static int HARDMAX = 120000;

static float partial_score(const State *s) {
    double t = s->esum_t / 94.0;
    double r = s->esum_r / 95.0;
    double b = s->esum_b / 96.0;
    double g = s->esum_g / 95.0;
    return (float)(t + TRIW * r + BIW * b + G2W * g);
}

/* Expected LM value of a window under the unigram completion model,
   given currently determined letters (-1 = undetermined); exact LM
   value when the window is fully determined. Tables from
   round55-mklm.py (soft-decision scoring). */
static inline float exp_tetra(const int8_t *P, int w) {
    int a = P[w], b = P[w + 1], c = P[w + 2], d = P[w + 3];
    int u = (a < 0) + (b < 0) + (c < 0) + (d < 0);
    if (u == 0) return TETRA[((a * 26 + b) * 26 + c) * 26 + d];
    if (u == 4) return E0T;
    if (u == 1) {
        if (a < 0) return ET1[(b * 26 + c) * 26 + d];
        if (b < 0) return ET1[17576 + (a * 26 + c) * 26 + d];
        if (c < 0) return ET1[2 * 17576 + (a * 26 + b) * 26 + d];
        return ET1[3 * 17576 + (a * 26 + b) * 26 + c];
    }
    if (u == 3) {
        if (a >= 0) return ET3[a];
        if (b >= 0) return ET3[26 + b];
        if (c >= 0) return ET3[2 * 26 + c];
        return ET3[3 * 26 + d];
    }
    int pat, k;
    if (a < 0 && b < 0)      { pat = 0; k = c * 26 + d; }
    else if (a < 0 && c < 0) { pat = 1; k = b * 26 + d; }
    else if (a < 0)          { pat = 2; k = b * 26 + c; }
    else if (b < 0 && c < 0) { pat = 3; k = a * 26 + d; }
    else if (b < 0)          { pat = 4; k = a * 26 + c; }
    else                     { pat = 5; k = a * 26 + b; }
    return ET2[pat * 676 + k];
}
static inline float exp_tri(const int8_t *P, int w) {
    int a = P[w], b = P[w + 1], c = P[w + 2];
    int u = (a < 0) + (b < 0) + (c < 0);
    if (u == 0) return TRI[(a * 26 + b) * 26 + c];
    if (u == 3) return E0R;
    if (u == 1) {
        if (a < 0) return ER1[b * 26 + c];
        if (b < 0) return ER1[676 + a * 26 + c];
        return ER1[2 * 676 + a * 26 + b];
    }
    if (a >= 0) return ER2[a];
    if (b >= 0) return ER2[26 + b];
    return ER2[2 * 26 + c];
}
static inline float exp_bi(int x, int y) {
    if (x >= 0 && y >= 0) return BI[x * 26 + y];
    if (x < 0 && y < 0) return E0B;
    if (x < 0) return EB1[y];
    return EB1[26 + x];
}

/* called exactly once per position, at the moment it becomes
   determined (P[t] already holds the new value): refresh the
   expected-value sums of every window/triple/pair touching t —
   subtract expectations computed with t undetermined, add with
   t determined */
static void det_update(State *s, int t) {
    int v = s->P[t];
    s->P[t] = -1;
    for (int a = 0; a < 4; a++) { int w = win_of[t][a]; if (w >= 0) s->esum_t -= exp_tetra(s->P, w); }
    for (int a = 0; a < 3; a++) { int w = tri_of[t][a]; if (w >= 0) s->esum_r -= exp_tri(s->P, w); }
    if (t > 0) s->esum_b -= exp_bi(s->P[t - 1], s->P[t]);
    if (t < N - 1) s->esum_b -= exp_bi(s->P[t], s->P[t + 1]);
    if (t > 1) s->esum_g -= exp_bi(s->P[t - 2], s->P[t]);
    if (t < N - 2) s->esum_g -= exp_bi(s->P[t], s->P[t + 2]);
    s->P[t] = (int8_t)v;
    for (int a = 0; a < 4; a++) { int w = win_of[t][a]; if (w >= 0) s->esum_t += exp_tetra(s->P, w); }
    for (int a = 0; a < 3; a++) { int w = tri_of[t][a]; if (w >= 0) s->esum_r += exp_tri(s->P, w); }
    if (t > 0) s->esum_b += exp_bi(s->P[t - 1], s->P[t]);
    if (t < N - 1) s->esum_b += exp_bi(s->P[t], s->P[t + 1]);
    if (t > 1) s->esum_g += exp_bi(s->P[t - 2], s->P[t]);
    if (t < N - 2) s->esum_g += exp_bi(s->P[t], s->P[t + 2]);
}

static void try_det(State *s, int t) {
    if (s->P[t] >= 0 || s->need[t] < 0) return;
    int8_t v = s->invPA[(uint8_t)s->need[t]];
    if (v < 0) return;
    s->P[t] = v;
    det_update(s, t);
}

static void apply_ca(State *s, int c, int v) {
    s->iaCA[c] = (int8_t)v;
    s->invCA[v] = (int8_t)c;
    for (int i = 0; i < cnt_c[c]; i++) {
        int t = pos_of_c[c][i];
        s->need[t] = (int8_t)MOD26(v - kk[t]);
        try_det(s, t);
    }
}

static void apply_pa(State *s, int letter, int slot) {
    s->iaPA[letter] = (int8_t)slot;
    s->invPA[slot] = (int8_t)letter;
    for (int t = 0; t < N; t++)
        if (s->need[t] == slot) try_det(s, t);
}

static int comp_collides(const State *s, int ci, int off) {
    for (int i = 0; i < comp_npa[ci]; i++)
        if (s->invPA[MOD26(comp_pa_pot[ci][i] + off)] >= 0) return 1;
    for (int i = 0; i < comp_nca[ci]; i++)
        if (s->invCA[MOD26(comp_ca_pot[ci][i] + off)] >= 0) return 1;
    return 0;
}

static void apply_comp(State *s, int ci, int off) {
    for (int i = 0; i < comp_nca[ci]; i++) {
        int c = comp_ca[ci][i], v = MOD26(comp_ca_pot[ci][i] + off);
        s->iaCA[c] = (int8_t)v;
        s->invCA[v] = (int8_t)c;
        for (int j = 0; j < cnt_c[c]; j++) {
            int t = pos_of_c[c][j];
            s->need[t] = (int8_t)MOD26(v - kk[t]);
        }
    }
    for (int i = 0; i < comp_npa[ci]; i++) {
        int l = comp_pa[ci][i], sl = MOD26(comp_pa_pot[ci][i] + off);
        s->iaPA[l] = (int8_t)sl;
        s->invPA[sl] = (int8_t)l;
    }
    for (int t = 0; t < N; t++) try_det(s, t);
}

static void decrypt(const int8_t *iaPA, const int8_t *iaCA, int8_t *P) {
    int8_t invPA[26];
    for (int i = 0; i < 26; i++) invPA[(uint8_t)iaPA[i]] = (int8_t)i;
    for (int t = 0; t < N; t++)
        P[t] = invPA[MOD26(iaCA[ct[t]] - kk[t])];
}

static double exact_noncrib(const int8_t *P) {
    double s = 0;
    for (int i = 0; i < n_win_nc; i++) {
        int w = win_nc[i];
        s += TETRA[((P[w] * 26 + P[w + 1]) * 26 + P[w + 2]) * 26 + P[w + 3]];
    }
    return s / n_win_nc;
}

static void init_root(State *s) {
    memset(s, -1, sizeof *s);
    s->esum_t = s->esum_r = s->esum_b = s->esum_g = 0;
    s->score = 0;
    for (int t = 0; t < N; t++) s->P[t] = (int8_t)crib_pt[t];
    for (int w = 0; w <= N - 4; w++) s->esum_t += exp_tetra(s->P, w);
    for (int w = 0; w <= N - 3; w++) s->esum_r += exp_tri(s->P, w);
    for (int t = 0; t < N - 1; t++) s->esum_b += exp_bi(s->P[t], s->P[t + 1]);
    for (int t = 0; t < N - 2; t++) s->esum_g += exp_bi(s->P[t], s->P[t + 2]);
    s->score = partial_score(s);
}

/* ---------- beam ---------- */
static State *beam_a, *beam_b;
static int *idxbuf;
static uint64_t *hashbuf;
static size_t cap_b = 0;

static uint64_t state_hash(const State *s) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < 26; i++) { h ^= (uint8_t)s->iaPA[i]; h *= 1099511628211ULL; }
    for (int i = 0; i < 26; i++) { h ^= (uint8_t)s->iaCA[i]; h *= 1099511628211ULL; }
    return h;
}

static int cmp_hash_score(const void *a, const void *b) {
    int ia = *(const int *)a, ib = *(const int *)b;
    if (hashbuf[ia] != hashbuf[ib]) return hashbuf[ia] < hashbuf[ib] ? -1 : 1;
    float sa = beam_b[ia].score, sb = beam_b[ib].score;
    if (sa != sb) return sa < sb ? 1 : -1;
    return ia - ib;
}

static int cmp_score(const void *a, const void *b) {
    int ia = *(const int *)a, ib = *(const int *)b;
    float sa = beam_b[ia].score, sb = beam_b[ib].score;
    if (sa != sb) return sa < sb ? 1 : -1;
    return ia - ib;
}

int main(int argc, char **argv) {
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    if (argc < 2) { fprintf(stderr, "usage: solverx jobfile [lm.bin]\n"); return 2; }
    const char *lmpath = argc > 2 ? argv[2] : "round55-lm.bin";
    int fd = open(lmpath, O_RDONLY);
    if (fd < 0) { perror("lm open"); return 2; }
    struct stat st;
    fstat(fd, &st);
    float *lm = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (lm == MAP_FAILED) { perror("mmap"); return 2; }
    TETRA = lm;
    TRI = lm + 26 * 26 * 26 * 26;
    BI = TRI + 26 * 26 * 26;
    ET1 = BI + 26 * 26;
    ET2 = ET1 + 4 * 17576;
    ET3 = ET2 + 6 * 676;
    ER1 = ET3 + 4 * 26;
    ER2 = ER1 + 3 * 676;
    EB1 = ER2 + 3 * 26;
    E0T = EB1[52]; E0R = EB1[53]; E0B = EB1[54];

    /* ---- parse job ---- */
    char ct_s[256] = "", cribpos_s[1024] = "", cribpt_s[256] = "",
         variant[8] = "V1", primer_s[64] = "", truept_s[256] = "",
         truepa_s[64] = "", trueca_s[64] = "", digits_s[256] = "";
    int base = 10;
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("job open"); return 2; }
    char line[2048];
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        char *val = eq + 1;
        val[strcspn(val, "\r\n")] = 0;
        if (!strcmp(line, "CT")) strcpy(ct_s, val);
        else if (!strcmp(line, "CRIBPOS")) strcpy(cribpos_s, val);
        else if (!strcmp(line, "CRIBPT")) strcpy(cribpt_s, val);
        else if (!strcmp(line, "VARIANT")) strcpy(variant, val);
        else if (!strcmp(line, "BASE")) base = atoi(val);
        else if (!strcmp(line, "PRIMER")) strcpy(primer_s, val);
        else if (!strcmp(line, "DIGITS")) strcpy(digits_s, val);
        else if (!strcmp(line, "TRUEPT")) strcpy(truept_s, val);
        else if (!strcmp(line, "TRUEPA")) strcpy(truepa_s, val);
        else if (!strcmp(line, "TRUECA")) strcpy(trueca_s, val);
        else if (!strcmp(line, "BEAM1")) BEAM1 = atoi(val);
        else if (!strcmp(line, "BEAM2")) BEAM2 = atoi(val);
        else if (!strcmp(line, "MU")) MU = atof(val);
        else if (!strcmp(line, "MU3")) MU3 = atof(val);
        else if (!strcmp(line, "MU2")) MU2 = atof(val);
        else if (!strcmp(line, "TRIW")) TRIW = atof(val);
        else if (!strcmp(line, "BIW")) BIW = atof(val);
        else if (!strcmp(line, "G2W")) G2W = atof(val);
        else if (!strcmp(line, "POLISH")) POLISH = atoi(val);
        else if (!strcmp(line, "EPSBAND")) EPSBAND = atof(val);
        else if (!strcmp(line, "HARDMAX")) HARDMAX = atoi(val);
    }
    fclose(f);
    if ((int)strlen(ct_s) != N) { fprintf(stderr, "CT length != 97\n"); return 2; }
    for (int i = 0; i < N; i++) { ct[i] = ct_s[i] - 'A'; is_crib[i] = 0; crib_pt[i] = -1; }
    {
        int pos[64], np = 0;
        char *save = NULL, *tok = strtok_r(cribpos_s, ",", &save);
        while (tok) { pos[np++] = atoi(tok); tok = strtok_r(NULL, ",", &save); }
        if (np != (int)strlen(cribpt_s)) { fprintf(stderr, "crib mismatch\n"); return 2; }
        for (int i = 0; i < np; i++) { is_crib[pos[i]] = 1; crib_pt[pos[i]] = cribpt_s[i] - 'A'; }
    }
    int L = strlen(primer_s);
    {
        int d[512];
        if (digits_s[0]) {
            if ((int)strlen(digits_s) != N) {
                fprintf(stderr, "DIGITS length != 97\n"); return 2;
            }
            for (int i = 0; i < N; i++) {
                d[i] = digits_s[i] - '0';
                if (d[i] < 0 || d[i] >= base) {
                    fprintf(stderr, "DIGITS digit out of base\n");
                    return 2;
                }
            }
        } else {
            for (int i = 0; i < L; i++) d[i] = primer_s[i] - '0';
            for (int i = L; i < N; i++)
                d[i] = (!strcmp(variant, "V1") ? d[i - L] + d[i - L + 1]
                                               : d[i - L] + d[i - 1]) % base;
        }
        for (int i = 0; i < N; i++) kk[i] = d[i];
    }
    for (int c = 0; c < 26; c++) cnt_c[c] = 0;
    for (int t = 0; t < N; t++) pos_of_c[ct[t]][cnt_c[ct[t]]++] = t;
    for (int t = 0; t < N; t++) {
        int a = 0;
        for (int w = t - 3; w <= t; w++) win_of[t][a++] = (w >= 0 && w <= N - 4) ? w : -1;
        a = 0;
        for (int w = t - 2; w <= t; w++) tri_of[t][a++] = (w >= 0 && w <= N - 3) ? w : -1;
    }
    n_win_nc = 0;
    for (int w = 0; w <= N - 4; w++)
        if (!is_crib[w] && !is_crib[w + 1] && !is_crib[w + 2] && !is_crib[w + 3])
            win_nc[n_win_nc++] = w;

    /* ---- potentials / components ---- */
    {
        int adj[52][52], adjw[52][52], deg[52] = {0};
        for (int t = 0; t < N; t++) if (is_crib[t]) {
            int u = crib_pt[t], v = 26 + ct[t], w = kk[t];
            adj[u][deg[u]] = v; adjw[u][deg[u]++] = w;
            adj[v][deg[v]] = u; adjw[v][deg[v]++] = -w;
        }
        for (int i = 0; i < 52; i++) pot[i] = -999;
        ncomp = 0;
        for (int s0 = 0; s0 < 52; s0++) {
            if (deg[s0] == 0 || pot[s0] != -999) continue;
            int cid = ncomp, stack[52], sp = 0, nn = 0;
            pot[s0] = 0;
            stack[sp++] = s0;
            while (sp) {
                int u = stack[--sp];
                comp_nodes[cid][nn++] = u;
                for (int e = 0; e < deg[u]; e++) {
                    int v = adj[u][e], want = MOD26(pot[u] + adjw[u][e]);
                    if (pot[v] == -999) { pot[v] = want; stack[sp++] = v; }
                    else if (pot[v] != want) { printf("RESULT primer=%s INFEASIBLE\n", primer_s); return 0; }
                }
            }
            comp_nn[cid] = nn;
            ncomp++;
        }
        for (int i = 0; i < 26; i++) involved_pa[i] = involved_ca[i] = 0;
        for (int c = 0; c < ncomp; c++) {
            comp_npa[c] = comp_nca[c] = 0;
            for (int i = 0; i < comp_nn[c]; i++) {
                int nd = comp_nodes[c][i];
                if (nd < 26) {
                    comp_pa[c][comp_npa[c]] = nd;
                    comp_pa_pot[c][comp_npa[c]++] = pot[nd];
                    involved_pa[nd] = 1;
                } else {
                    comp_ca[c][comp_nca[c]] = nd - 26;
                    comp_ca_pot[c][comp_nca[c]++] = pot[nd];
                    involved_ca[nd - 26] = 1;
                }
            }
            for (int i = 0; i < comp_npa[c]; i++)
                for (int j = i + 1; j < comp_npa[c]; j++)
                    if (comp_pa_pot[c][i] == comp_pa_pot[c][j]) {
                        printf("RESULT primer=%s INFEASIBLE\n", primer_s); return 0;
                    }
            for (int i = 0; i < comp_nca[c]; i++)
                for (int j = i + 1; j < comp_nca[c]; j++)
                    if (comp_ca_pot[c][i] == comp_ca_pot[c][j]) {
                        printf("RESULT primer=%s INFEASIBLE\n", primer_s); return 0;
                    }
        }
        for (int i = 0; i < ncomp; i++) comp_order[i] = i;
        for (int i = 0; i < ncomp; i++)
            for (int j = i + 1; j < ncomp; j++)
                if (comp_nn[comp_order[j]] > comp_nn[comp_order[i]] ||
                    (comp_nn[comp_order[j]] == comp_nn[comp_order[i]] &&
                     comp_nodes[comp_order[j]][0] < comp_nodes[comp_order[i]][0])) {
                    int tmp = comp_order[i]; comp_order[i] = comp_order[j]; comp_order[j] = tmp;
                }
        n_free_pa = n_free_ca = 0;
        for (int i = 0; i < 26; i++) {
            if (!involved_pa[i]) free_pa[n_free_pa++] = i;
            if (!involved_ca[i]) free_ca[n_free_ca++] = i;
        }
    }

    /* ---- unified move list ----
       move types: 2 = component, 0 = free CA letter, 1 = free PA letter.
       Level 0 is always comp_order[0] (offset fixed to 0: shift anchor).
       Remaining moves sorted by impact desc; ties: component, CA, PA;
       then by id asc. */
    int mv_type[80], mv_what[80], nmoves, last_comp_lev;
    {
        State ref;
        init_root(&ref);
        for (int oi = 0; oi < ncomp; oi++) {
            int ci = comp_order[oi];
            int lim = (oi == 0) ? 1 : 26, placed = 0;
            for (int o = 0; o < lim; o++)
                if (!comp_collides(&ref, ci, o)) { apply_comp(&ref, ci, o); placed = 1; break; }
            if (!placed) break;
        }
        int demand[26] = {0};
        for (int t = 0; t < N; t++) if (ref.need[t] >= 0) demand[(uint8_t)ref.need[t]]++;
        int slots[26], ns = 0;
        for (int j = 0; j < 26; j++) if (ref.invPA[j] < 0) slots[ns++] = j;
        for (int i = 0; i < ns; i++)
            for (int j = i + 1; j < ns; j++)
                if (demand[slots[j]] > demand[slots[i]]) { int t2 = slots[i]; slots[i] = slots[j]; slots[j] = t2; }
        int impact_pa[26] = {0};
        for (int i = 0; i < n_free_pa && i < ns; i++) impact_pa[free_pa[i]] = demand[slots[i]];
        typedef struct { int type, what, impact; } Mv;
        Mv mv[80];
        int nm = 0;
        mv[nm].type = 2; mv[nm].what = comp_order[0]; mv[nm].impact = 1 << 28; nm++;
        for (int oi = 1; oi < ncomp; oi++) {
            int ci = comp_order[oi], imp = 2 * comp_npa[ci] + comp_nca[ci];
            for (int i = 0; i < comp_nca[ci]; i++) imp += cnt_c[comp_ca[ci][i]];
            mv[nm].type = 2; mv[nm].what = ci; mv[nm].impact = imp; nm++;
        }
        for (int i = 0; i < n_free_ca; i++) { mv[nm].type = 0; mv[nm].what = free_ca[i]; mv[nm].impact = cnt_c[free_ca[i]]; nm++; }
        for (int i = 0; i < n_free_pa; i++) { mv[nm].type = 1; mv[nm].what = free_pa[i]; mv[nm].impact = impact_pa[free_pa[i]]; nm++; }
        /* sort tail (index 1..) by impact desc, type order 2,0,1, id asc */
        for (int i = 1; i < nm; i++)
            for (int j = i + 1; j < nm; j++) {
                int prio_j = mv[j].type == 2 ? 0 : mv[j].type;
                int prio_i = mv[i].type == 2 ? 0 : mv[i].type;
                if (mv[j].impact > mv[i].impact ||
                    (mv[j].impact == mv[i].impact && prio_j < prio_i) ||
                    (mv[j].impact == mv[i].impact && prio_j == prio_i && mv[j].what < mv[i].what)) {
                    Mv tmp = mv[i]; mv[i] = mv[j]; mv[j] = tmp;
                }
            }
        nmoves = nm;
        last_comp_lev = 0;
        for (int i = 0; i < nm; i++) {
            mv_type[i] = mv[i].type; mv_what[i] = mv[i].what;
            if (mv[i].type == 2) last_comp_lev = i;
        }
    }

    /* ---- beam ---- */
    beam_a = malloc(sizeof(State) * (HARDMAX + 8));
    if (!beam_a) { fprintf(stderr, "alloc fail\n"); return 2; }
    init_root(&beam_a[0]);
    int na = 1, det_after_A = 0;
    int dbg = strlen(truepa_s) == 26 && strlen(trueca_s) == 26;
    State truth;
    int8_t tPA[26], tCA[26];
    if (dbg) {
        for (int j = 0; j < 26; j++) {
            tPA[truepa_s[j] - 'A'] = (int8_t)j;
            tCA[trueca_s[j] - 'A'] = (int8_t)j;
        }
        init_root(&truth);
    }
    for (int lev = 0; lev < nmoves; lev++) {
        int W = lev <= last_comp_lev ? BEAM1 : BEAM2;
        size_t need = (size_t)na * 26 + 64;
        if (need > cap_b) {
            free(beam_b); free(idxbuf); free(hashbuf);
            beam_b = malloc(sizeof(State) * need);
            idxbuf = malloc(sizeof(int) * need);
            hashbuf = malloc(sizeof(uint64_t) * need);
            if (!beam_b || !idxbuf || !hashbuf) { fprintf(stderr, "alloc fail\n"); return 2; }
            cap_b = need;
        }
        int nb = 0;
        for (int si = 0; si < na; si++) {
            State *s = &beam_a[si];
            if (mv_type[lev] == 2) {
                int ci = mv_what[lev];
                int lim = (lev == 0) ? 1 : 26;
                for (int o = 0; o < lim; o++) {
                    if (comp_collides(s, ci, o)) continue;
                    beam_b[nb] = *s;
                    apply_comp(&beam_b[nb], ci, o);
                    beam_b[nb].score = partial_score(&beam_b[nb]);
                    nb++;
                }
            } else if (mv_type[lev] == 0) {
                int c = mv_what[lev];
                for (int v = 0; v < 26; v++) {
                    if (s->invCA[v] >= 0) continue;
                    beam_b[nb] = *s;
                    apply_ca(&beam_b[nb], c, v);
                    beam_b[nb].score = partial_score(&beam_b[nb]);
                    nb++;
                }
            } else {
                int l = mv_what[lev];
                for (int sl = 0; sl < 26; sl++) {
                    if (s->invPA[sl] >= 0) continue;
                    beam_b[nb] = *s;
                    apply_pa(&beam_b[nb], l, sl);
                    beam_b[nb].score = partial_score(&beam_b[nb]);
                    nb++;
                }
            }
        }
        if (nb == 0) { printf("RESULT primer=%s BEAM_EMPTY lev=%d\n", primer_s, lev); return 0; }
        for (int i = 0; i < nb; i++) { idxbuf[i] = i; hashbuf[i] = state_hash(&beam_b[i]); }
        qsort(idxbuf, nb, sizeof(int), cmp_hash_score);
        int keep = 0;
        for (int i = 0; i < nb; i++) {
            if (keep > 0) {
                int prev = idxbuf[keep - 1], cur = idxbuf[i];
                if (hashbuf[prev] == hashbuf[cur] &&
                    !memcmp(beam_b[prev].iaPA, beam_b[cur].iaPA, 26) &&
                    !memcmp(beam_b[prev].iaCA, beam_b[cur].iaCA, 26))
                    continue;
            }
            idxbuf[keep++] = idxbuf[i];
        }
        qsort(idxbuf, keep, sizeof(int), cmp_score);
        {
            int kk2 = keep < W ? keep : W;
            if (kk2 > 0 && EPSBAND > 0) {
                /* near-tie rescue: keep every state within EPSBAND of
                   the W-th score, up to HARDMAX */
                float thr = beam_b[idxbuf[kk2 - 1]].score - (float)EPSBAND;
                while (kk2 < keep && kk2 < HARDMAX &&
                       beam_b[idxbuf[kk2]].score >= thr)
                    kk2++;
            }
            if (kk2 > HARDMAX) kk2 = HARDMAX;
            for (int i = 0; i < kk2; i++) beam_a[i] = beam_b[idxbuf[i]];
            na = kk2;
        }
        if (lev == last_comp_lev) {
            int d = 0;
            for (int t = 0; t < N; t++)
                if (!is_crib[t] && beam_a[0].P[t] >= 0) d++;
            det_after_A = d;
        }
        if (dbg) {
            if (mv_type[lev] == 2) {
                int ci = mv_what[lev];
                int nd = comp_nodes[ci][0];
                int off = nd < 26 ? MOD26(tPA[nd] - pot[nd])
                                  : MOD26(tCA[nd - 26] - pot[nd]);
                apply_comp(&truth, ci, off);
            } else if (mv_type[lev] == 0) {
                apply_ca(&truth, mv_what[lev], tCA[mv_what[lev]]);
            } else {
                apply_pa(&truth, mv_what[lev], tPA[mv_what[lev]]);
            }
            truth.score = partial_score(&truth);
            int alive = 0;
            for (int i = 0; i < na && !alive; i++)
                if (!memcmp(beam_a[i].P, truth.P, N)) alive = 1;
            fprintf(stderr, "DBG lev=%d type=%d cutoff=%.4f truth=%.4f alive=%d na=%d\n",
                    lev, mv_type[lev], beam_a[na - 1].score, truth.score, alive, na);
        }
    }

    /* ---- exact rescoring of top candidates ---- */
    int ntop = na < 64 ? na : 64;
    double best_sc = -1e9;
    State best = beam_a[0];
    for (int i = 0; i < ntop; i++) {
        int8_t P[N];
        decrypt(beam_a[i].iaPA, beam_a[i].iaCA, P);
        double sc = exact_noncrib(P);
        if (sc > best_sc) { best_sc = sc; best = beam_a[i]; }
    }
    int8_t Pbest[N];
    decrypt(best.iaPA, best.iaCA, Pbest);
    for (int t = 0; t < N; t++)
        if (is_crib[t] && Pbest[t] != crib_pt[t]) {
            printf("RESULT primer=%s CRIB_VIOLATION\n", primer_s);
            return 0;
        }

    /* ---- polish: coordinate ascent on the non-crib score ---- */
    int8_t piaPA[26], piaCA[26];
    memcpy(piaPA, best.iaPA, 26);
    memcpy(piaCA, best.iaCA, 26);
    double psc = best_sc;
    if (POLISH) {
        int off_cur[52];
        for (int c = 0; c < ncomp; c++) {
            int nd = comp_nodes[c][0];
            off_cur[c] = nd < 26 ? MOD26(piaPA[nd] - pot[nd])
                                 : MOD26(piaCA[nd - 26] - pot[nd]);
        }
        for (int sweep = 0; sweep < 60; sweep++) {
            double bmv = psc;
            int8_t bPA[26], bCA[26];
            memcpy(bPA, piaPA, 26); memcpy(bCA, piaCA, 26);
            int b_off[52]; memcpy(b_off, off_cur, sizeof b_off);
            for (int i = 0; i < n_free_pa; i++)
                for (int j = i + 1; j < n_free_pa; j++) {
                    int8_t tPA[26], tCA[26];
                    memcpy(tPA, piaPA, 26); memcpy(tCA, piaCA, 26);
                    int l1 = free_pa[i], l2 = free_pa[j];
                    int8_t tmp = tPA[l1]; tPA[l1] = tPA[l2]; tPA[l2] = tmp;
                    int8_t P[N];
                    decrypt(tPA, tCA, P);
                    double sc = exact_noncrib(P);
                    if (sc > bmv + 1e-9) { bmv = sc; memcpy(bPA, tPA, 26); memcpy(bCA, tCA, 26); }
                }
            for (int i = 0; i < n_free_ca; i++)
                for (int j = i + 1; j < n_free_ca; j++) {
                    int8_t tPA[26], tCA[26];
                    memcpy(tPA, piaPA, 26); memcpy(tCA, piaCA, 26);
                    int l1 = free_ca[i], l2 = free_ca[j];
                    int8_t tmp = tCA[l1]; tCA[l1] = tCA[l2]; tCA[l2] = tmp;
                    int8_t P[N];
                    decrypt(tPA, tCA, P);
                    double sc = exact_noncrib(P);
                    if (sc > bmv + 1e-9) { bmv = sc; memcpy(bPA, tPA, 26); memcpy(bCA, tCA, 26); }
                }
            for (int c = 0; c < ncomp; c++) {
                for (int o = 0; o < 26; o++) {
                    if (o == off_cur[c]) continue;
                    int8_t tPA[26], tCA[26];
                    memcpy(tPA, piaPA, 26); memcpy(tCA, piaCA, 26);
                    for (int i = 0; i < comp_npa[c]; i++)
                        tPA[comp_pa[c][i]] = (int8_t)MOD26(comp_pa_pot[c][i] + o);
                    for (int i = 0; i < comp_nca[c]; i++)
                        tCA[comp_ca[c][i]] = (int8_t)MOD26(comp_ca_pot[c][i] + o);
                    int bad = 0, seen[26] = {0};
                    for (int i = 0; i < 26 && !bad; i++) { if (seen[(uint8_t)tPA[i]]) bad = 1; seen[(uint8_t)tPA[i]] = 1; }
                    memset(seen, 0, sizeof seen);
                    for (int i = 0; i < 26 && !bad; i++) { if (seen[(uint8_t)tCA[i]]) bad = 1; seen[(uint8_t)tCA[i]] = 1; }
                    if (bad) continue;
                    int8_t P[N];
                    decrypt(tPA, tCA, P);
                    double sc = exact_noncrib(P);
                    if (sc > bmv + 1e-9) {
                        bmv = sc; memcpy(bPA, tPA, 26); memcpy(bCA, tCA, 26);
                        memcpy(b_off, off_cur, sizeof b_off); b_off[c] = o;
                    }
                }
            }
            if (bmv <= psc + 1e-9) break;
            psc = bmv;
            memcpy(piaPA, bPA, 26); memcpy(piaCA, bCA, 26);
            memcpy(off_cur, b_off, sizeof b_off);
        }
    }
    int8_t Ppol[N];
    decrypt(piaPA, piaCA, Ppol);

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double el = (ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) / 1e9;

    char dec[128], decp[128], pa_s[27], ca_s[27], pap_s[27], cap_s[27];
    for (int t = 0; t < N; t++) { dec[t] = 'A' + Pbest[t]; decp[t] = 'A' + Ppol[t]; }
    dec[N] = decp[N] = 0;
    {
        int8_t inv[26];
        for (int i = 0; i < 26; i++) inv[(uint8_t)best.iaPA[i]] = (int8_t)i;
        for (int i = 0; i < 26; i++) pa_s[i] = 'A' + inv[i];
        for (int i = 0; i < 26; i++) inv[(uint8_t)best.iaCA[i]] = (int8_t)i;
        for (int i = 0; i < 26; i++) ca_s[i] = 'A' + inv[i];
        for (int i = 0; i < 26; i++) inv[(uint8_t)piaPA[i]] = (int8_t)i;
        for (int i = 0; i < 26; i++) pap_s[i] = 'A' + inv[i];
        for (int i = 0; i < 26; i++) inv[(uint8_t)piaCA[i]] = (int8_t)i;
        for (int i = 0; i < 26; i++) cap_s[i] = 'A' + inv[i];
        pa_s[26] = ca_s[26] = pap_s[26] = cap_s[26] = 0;
    }
    printf("RESULT primer=%s variant=%s base=%d L=%d ncomp=%d detA=%d "
           "constructive=%.4f polished=%.4f dec=%s decp=%s PA=%s CA=%s "
           "PAp=%s CAp=%s",
           primer_s, variant, base, L, ncomp, det_after_A, best_sc, psc,
           dec, decp, pa_s, ca_s, pap_s, cap_s);
    if (strlen(truept_s) == N) {
        int okc = 0, okp = 0, nnc = 0;
        for (int t = 0; t < N; t++) if (!is_crib[t]) {
            nnc++;
            if (dec[t] == truept_s[t]) okc++;
            if (decp[t] == truept_s[t]) okp++;
        }
        printf(" acc=%.4f accp=%.4f", (double)okc / nnc, (double)okp / nnc);
    }
    printf(" time=%.2f\n", el);
    return 0;
}
