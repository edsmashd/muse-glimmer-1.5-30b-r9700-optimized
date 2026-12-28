/* Exact Muse Glimmer 1.5 chat-template batch tokenizer (uses exact src/chat.c + src/tok.c).
 * Usage: ie-tok-batch.exe <model.gguf> <prompts.jsonl> <out_dir>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common.h"
#include "gguf.h"
#include "model.h"
#include "tok.h"
#include "json.h"
#include "chat.h"

int main(int argc, char **argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: %s <model.gguf> <prompts.jsonl> <out_dir>\n", argv[0]);
    return 1;
  }
  gguf_file g = {0};
  gguf_open(&g, argv[1]);
  model m = {0};
  model_load(&m, &g);
  char err[512] = {0};
  tokenizer *tok = tok_open(&m, &g, err, sizeof err);
  if (!tok) ie_die("tok_open: %s", err);

  FILE *f = fopen(argv[2], "rb");
  if (!f) ie_die("cannot open %s", argv[2]);
  char *line = malloc(1 << 20);
  if (!line) ie_die("oom");
  size_t count = 0;
  while (fgets(line, 1 << 20, f)) {
    size_t len = strlen(line);
    while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
    if (!len) continue;
    jval *root = json_parse(line, len, err, sizeof err);
    if (!root) ie_die("json_parse line %zu: %s", count + 1, err);
    const jval *jn = json_get(root, "name");
    const jval *je = json_get(root, "effort");
    const jval *jm = json_get(root, "messages");
    const jval *jt = json_get(root, "tools");
    if (!jn || jn->t != J_STR || !jm) ie_die("line %zu missing name/messages", count + 1);
    const char *eff = (je && je->t == J_STR) ? je->str : "medium";
    chat_prompt cp = {0};
    if (!chat_render_muse_glimmer(jm, jt, eff, 0, &cp, err, sizeof err))
      ie_die("chat_render line %zu: %s", count + 1, err);
    tok_ids ids = {0};
    size_t cur = 0;
    for (size_t i = 0; i < cp.n_seg; i++) {
      const chat_seg *sg = &cp.seg[i];
      if (sg->off > cur)
        tok_encode(tok, cp.text.p + cur, sg->off - cur, 1, &ids);
      if (sg->kind == SEG_CTRL && sg->n)
        tok_encode(tok, cp.text.p + sg->off, sg->n, 1, &ids);
      else if (sg->kind == SEG_TEXT && sg->n)
        tok_encode(tok, cp.text.p + sg->off, sg->n, 0, &ids);
      if (sg->off + sg->n > cur) cur = sg->off + sg->n;
    }
    if (cur < cp.text.n)
      tok_encode(tok, cp.text.p + cur, cp.text.n - cur, 1, &ids);
    char outp[1024];
    snprintf(outp, sizeof outp, "%s/%s.toks", argv[3], jn->str);
    FILE *fo = fopen(outp, "wb");
    if (!fo) ie_die("cannot write %s", outp);
    for (uint32_t i = 0; i < ids.n; i++)
      fprintf(fo, "%s%u", i ? " " : "", ids.v[i]);
    fputc('\n', fo);
    fclose(fo);
    tok_ids_free(&ids);
    chat_prompt_free(&cp);
    json_free(root);
    count++;
  }
  fclose(f);
  free(line);
  tok_close(tok);
  model_free(&m);
  gguf_close(&g);
  fprintf(stderr, "tok_batch_mg: tokenized %zu prompts into %s\n", count, argv[3]);
  return 0;
}
