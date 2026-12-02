"use client";

import * as React from "react";

import { Alert } from "@/components/ui/alert";
import { Field } from "@/components/ui/form";
import { Input, Select } from "@/components/ui/input";
import type { RagOptions } from "@/lib/api/labs/rag";

export interface PipelineState {
  strategy: string;
  chunk_size: string;
  chunk_overlap: string;
  emb_kind: string;
  emb_model: string;
  emb_base_url: string;
  retrieval: string;
  top_k: string;
  reranker: string;
  max_chars: string;
}

export const DEFAULT_PIPELINE: PipelineState = { strategy: "recursive", chunk_size: "400", chunk_overlap: "50", emb_kind: "hashing", emb_model: "hashing-v1", emb_base_url: "", retrieval: "hybrid", top_k: "5", reranker: "none", max_chars: "4000" };

const isInt = (v: string, min: number) => /^\d+$/.test(v.trim()) && Number(v) >= min;

export function pipelineErrors(s: PipelineState, parts: { retrieval: boolean }): Partial<Record<keyof PipelineState, string>> {
  const e: Partial<Record<keyof PipelineState, string>> = {};
  if (!isInt(s.chunk_size, 20)) e.chunk_size = "Chunk size must be a whole number ≥ 20";
  if (!isInt(s.chunk_overlap, 0)) e.chunk_overlap = "Overlap must be a whole number ≥ 0";
  else if (isInt(s.chunk_size, 1) && Number(s.chunk_overlap) >= Number(s.chunk_size)) e.chunk_overlap = "Overlap must be smaller than the chunk size";
  if (!s.emb_model.trim()) e.emb_model = "Embedding model is required";
  if (parts.retrieval) {
    if (!isInt(s.top_k, 1)) e.top_k = "Top-K must be a whole number ≥ 1";
    if (s.max_chars.trim() && !isInt(s.max_chars, 1)) e.max_chars = "Context budget must be a whole number";
  }
  return e;
}

export function pipelineBody(s: PipelineState) {
  return {
    chunking: { strategy: s.strategy, chunk_size: Number(s.chunk_size), chunk_overlap: Number(s.chunk_overlap) },
    embedding: { kind: s.emb_kind, model: s.emb_model.trim(), ...(s.emb_kind === "api" && s.emb_base_url.trim() ? { base_url: s.emb_base_url.trim() } : {}) },
    retrieval: { strategy: s.retrieval, top_k: Number(s.top_k), reranker: s.reranker },
    context: { max_chars: s.max_chars.trim() ? Number(s.max_chars) : null },
  };
}

/** Chunking + embedding (+ retrieval) controls, driven entirely by GET /rag/options. */
export function PipelineFields({ options, value, onChange, retrieval = true, idPrefix = "p" }: { options: RagOptions; value: PipelineState; onChange: (s: PipelineState) => void; retrieval?: boolean; idPrefix?: string }) {
  const errors = pipelineErrors(value, { retrieval });
  const set = (k: keyof PipelineState) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => onChange({ ...value, [k]: e.target.value });
  const emb = options.embedders.find((x) => x.kind === value.emb_kind);
  const rr = options.rerankers.find((x) => x.name === value.reranker);
  return (
    <div className="space-y-4">
      <div className="grid gap-4 sm:grid-cols-3">
        <Field label="Chunking strategy" id={`${idPrefix}-strategy`}>
          <Select value={value.strategy} onChange={set("strategy")}>
            {options.chunking_strategies.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </Select>
        </Field>
        <Field label="Chunk size (characters)" id={`${idPrefix}-size`} error={errors.chunk_size}>
          <Input inputMode="numeric" className="font-mono" value={value.chunk_size} onChange={set("chunk_size")} />
        </Field>
        <Field label="Chunk overlap" id={`${idPrefix}-overlap`} error={errors.chunk_overlap}>
          <Input inputMode="numeric" className="font-mono" value={value.chunk_overlap} onChange={set("chunk_overlap")} />
        </Field>
      </div>
      <div className="grid gap-4 sm:grid-cols-3">
        <Field label="Embedder" id={`${idPrefix}-emb`} hint={emb?.note ?? emb?.unavailable_reason}>
          <Select
            value={value.emb_kind}
            onChange={(e) => {
              const next = options.embedders.find((x) => x.kind === e.target.value);
              onChange({ ...value, emb_kind: e.target.value, emb_model: next?.models[0] ?? "" });
            }}
          >
            {options.embedders.map((x) => (
              <option key={x.kind} value={x.kind}>
                {x.kind}
                {x.is_neural ? "" : " (not neural)"}
                {x.available ? "" : " — unavailable"}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Embedding model" id={`${idPrefix}-model`} error={errors.emb_model} hint={`Vectors must have ${options.embedding_dimension} dimensions.`}>
          {emb && emb.models.length ? (
            <Select value={value.emb_model} onChange={set("emb_model")}>
              {emb.models.map((m) => (
                <option key={m}>{m}</option>
              ))}
            </Select>
          ) : (
            <Input className="font-mono" autoComplete="off" value={value.emb_model} onChange={set("emb_model")} placeholder="model name" />
          )}
        </Field>
        {value.emb_kind === "api" ? (
          <Field label="Embeddings base URL" id={`${idPrefix}-url`} hint="OpenAI-compatible /embeddings endpoint.">
            <Input className="font-mono" autoComplete="off" value={value.emb_base_url} onChange={set("emb_base_url")} placeholder="http://localhost:8001/v1" />
          </Field>
        ) : null}
      </div>
      {emb && !emb.available ? (
        <Alert tone="warning" title={`Embedder “${emb.kind}” is not available in this deployment`}>
          {emb.unavailable_reason} You can still submit; the API will answer with its own explanation.
        </Alert>
      ) : null}
      {retrieval ? (
        <>
          <div className="grid gap-4 sm:grid-cols-4">
            <Field label="Retrieval strategy" id={`${idPrefix}-retrieval`}>
              <Select value={value.retrieval} onChange={set("retrieval")}>
                {options.retrieval_strategies.map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </Select>
            </Field>
            <Field label="Top-K" id={`${idPrefix}-topk`} error={errors.top_k}>
              <Input inputMode="numeric" className="font-mono" value={value.top_k} onChange={set("top_k")} />
            </Field>
            <Field label="Reranker" id={`${idPrefix}-reranker`} hint={rr?.note}>
              <Select value={value.reranker} onChange={set("reranker")}>
                {options.rerankers.map((x) => (
                  <option key={x.name} value={x.name}>
                    {x.name}
                    {x.available ? "" : " — unavailable"}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Context budget (characters)" id={`${idPrefix}-ctx`} error={errors.max_chars} hint="Empty = no limit.">
              <Input inputMode="numeric" className="font-mono" value={value.max_chars} onChange={set("max_chars")} />
            </Field>
          </div>
          {rr && !rr.available ? (
            <Alert tone="warning" title={`Reranker “${rr.name}” is not available in this deployment`}>
              <span data-testid="reranker-unavailable">{rr.unavailable_reason}</span> You can still submit; the API will answer with its own explanation.
            </Alert>
          ) : null}
        </>
      ) : null}
    </div>
  );
}
