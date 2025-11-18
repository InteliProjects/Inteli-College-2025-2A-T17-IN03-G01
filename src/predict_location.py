#!/usr/bin/env python3
"""
Script standalone para inferência do modelo de predição de localização Chilli Beans.

Este script permite fazer predições usando o modelo treinado sem precisar do notebook.
Pode ser usado em aplicações web, APIs ou sistemas de produção.

Uso:
    python predict_location.py

Autor: Equipe Chilli Beans - Inteli 2025
Data: Gerado automaticamente pelo pipeline de treinamento
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import json
import argparse
import sys
import textwrap
import warnings
warnings.filterwarnings('ignore')

# ================================================================
# Configuração e Mapeamento de Features
# ================================================================
# Este dicionário permite que o usuário forneça nomes de colunas "amigáveis" ou
# versões usadas em diferentes etapas do notebook e ainda assim o modelo receba
# os nomes corretos que foram usados no treinamento.
###############################
# ADAPTAÇÃO DINÂMICA DE FEATURES
###############################
# O modelo salvo atual (RandomForestRegressor) utiliza os nomes ORIGINAIS:
# ['valor_medio','valor_std','valor_total','preco_medio','preco_std',
#  'estado_loja_<lambda>','regiao_cliente_<lambda>','lojas_tipo_<lambda>',
#  'categoria_chilli_<lambda>','total_clientes','variedade_produtos']
#
# O script originalmente esperava nomes AGREGADOS pós engenharia
# (valor_compra_mean, valor_compra_std, ...). Para compatibilidade,
# fornecemos sinônimos em AMBAS as direções. O fluxo agora:
# 1. Carrega o modelo
# 2. Detecta feature_names_in_ se existir
# 3. Usa essas features como EXPECTED_FEATURE_ORDER efetiva
# 4. Normaliza cada input convertendo qualquer sinônimo para o nome final

# Mapeamentos multi-direcionais: cada chave -> nome CANÔNICO (será sobreposto pós load)
FEATURE_SYNONYMS = {
    # Originais do modelo (canônicos se o modelo assim definir)
    'valor_medio': 'valor_medio',
    'valor_std': 'valor_std',
    'valor_total': 'valor_total',
    'preco_medio': 'preco_medio',
    'preco_std': 'preco_std',
    'estado_loja_<lambda>': 'estado_loja_<lambda>',
    'regiao_cliente_<lambda>': 'regiao_cliente_<lambda>',
    'lojas_tipo_<lambda>': 'lojas_tipo_<lambda>',
    'categoria_chilli_<lambda>': 'categoria_chilli_<lambda>',
    'total_clientes': 'total_clientes',
    'variedade_produtos': 'variedade_produtos',

    # Versões agregadas anteriores -> mapear para originais aproximados
    'valor_compra_mean': 'valor_medio',
    'valor_compra_std': 'valor_std',
    'valor_compra_sum': 'valor_total',
    'preco_produto_mean': 'preco_medio',
    'preco_produto_std': 'preco_std',
    'estado_loja_mode': 'estado_loja_<lambda>',
    'regiao_cliente_mode': 'regiao_cliente_<lambda>',
    'lojas_tipo_mode': 'lojas_tipo_<lambda>',
    'categoria_chilli_mode': 'categoria_chilli_<lambda>',
    'ID_Cliente_nunique': 'total_clientes',
    'nome_produto_nunique': 'variedade_produtos',

    # === Identidades para modelo alternativo (logistic regression) ===
    'faturamento_total': 'faturamento_total',
    'ticket_medio': 'ticket_medio',
    'num_vendas': 'num_vendas',
    'score': 'score',
    'Quantidade': 'Quantidade',
    'Preco_Custo': 'Preco_Custo',
    'Valor_Total': 'Valor_Total',
    'Preco_Varejo': 'Preco_Varejo',
    'Total_Preco_Varejo': 'Total_Preco_Varejo',
    'Total_Preco_Liquido': 'Total_Preco_Liquido',
    'Dim_Cliente.Cidade_cliente': 'Dim_Cliente.Cidade_cliente',
    'Dim_Cliente.Uf_Cliente': 'Dim_Cliente.Uf_Cliente',
    'Dim_Cliente.Estado_Civil': 'Dim_Cliente.Estado_Civil',
    'Dim_Lojas.Cidade_Emp': 'Dim_Lojas.Cidade_Emp',
    'Dim_Lojas.Estado_Emp': 'Dim_Lojas.Estado_Emp',
    'Dim_Lojas.Tipo_PDV': 'Dim_Lojas.Tipo_PDV',
    'Dim_Produtos.Cod_Auxiliar': 'Dim_Produtos.Cod_Auxiliar',
    'Dim_Produtos.Referencia': 'Dim_Produtos.Referencia',
    'Dim_Produtos.Nome': 'Dim_Produtos.Nome',
    'Dim_Produtos.Grupo_Produto': 'Dim_Produtos.Grupo_Produto',
    'Dim_Produtos.Sub_Grupo': 'Dim_Produtos.Sub_Grupo',
    'Dim_Produtos.Cor1': 'Dim_Produtos.Cor1',
    'Dim_Produtos.Cor2': 'Dim_Produtos.Cor2',
    'Dim_Produtos.Material1': 'Dim_Produtos.Material1',
    'Dim_Produtos.Material2': 'Dim_Produtos.Material2',
    'Dim_Produtos.Segmentacao': 'Dim_Produtos.Segmentacao',
    'Dim_Produtos.Shape': 'Dim_Produtos.Shape',
    'Dim_Produtos.Formato': 'Dim_Produtos.Formato',
    'Dim_Produtos.Sexo': 'Dim_Produtos.Sexo',
    'Dim_Produtos.Griffe': 'Dim_Produtos.Griffe',
    'Dim_Produtos.GRUPO_CHILLI': 'Dim_Produtos.GRUPO_CHILLI'
}

# Valores default (substituídos após carregar o modelo se possível)
EXPECTED_FEATURE_ORDER = [
    'valor_medio', 'valor_std', 'valor_total',
    'preco_medio', 'preco_std',
    'estado_loja_<lambda>', 'regiao_cliente_<lambda>', 'lojas_tipo_<lambda>', 'categoria_chilli_<lambda>',
    'total_clientes', 'variedade_produtos'
]

NUMERIC_FEATURES = set([
    'valor_medio', 'valor_std', 'valor_total',
    'preco_medio', 'preco_std', 'total_clientes', 'variedade_produtos'
])  # legado; usado apenas se não conseguirmos inferir dinamicamente

CATEGORICAL_FEATURES = set([
    'estado_loja_<lambda>', 'regiao_cliente_<lambda>', 'lojas_tipo_<lambda>', 'categoria_chilli_<lambda>'
])  # legado


def resolve_model_path(model_path: str) -> Path:
    """Resolve flexivelmente o caminho do modelo.

    Tenta nas seguintes opções:
        1. Caminho informado literal
        2. ./models/<nome>
        3. notebooks/models/<nome>
    """
    p = Path(model_path)
    if p.exists():
        return p
    # Se foi fornecido apenas o nome
    if not p.parent or str(p.parent) == '.':
        candidates = [
            Path('models') / p.name,
            Path('notebooks') / 'models' / p.name
        ]
        for c in candidates:
            if c.exists():
                return c
    raise FileNotFoundError(f"Modelo não encontrado em: {model_path}")


def _infer_expected_from_model(model):
    """Retorna lista de features conforme o objeto do modelo, se disponível."""
    if hasattr(model, 'feature_names_in_'):
        return list(model.feature_names_in_)
    # Tentar passos internos (ex: pipeline)
    if hasattr(model, 'named_steps'):
        for step in model.named_steps.values():
            if hasattr(step, 'feature_names_in_'):
                return list(step.feature_names_in_)
    return EXPECTED_FEATURE_ORDER


def normalize_input(location_data, expected_features=None, feature_synonyms=None, numeric_features=None):
    """Normaliza o input aplicando o dicionário de sinônimos e valida features.

    Args:
        location_data (dict|pd.DataFrame): entrada única ou múltiplas linhas.
        expected_features (list|None): ordem final desejada.
    Returns:
        pd.DataFrame pronto para passar ao modelo.
    Levanta:
        ValueError se features obrigatórias faltarem.
    """
    if feature_synonyms is None:
        feature_synonyms = FEATURE_SYNONYMS
    if expected_features is None:
        expected_features = EXPECTED_FEATURE_ORDER

    # Converter em DataFrame
    if isinstance(location_data, dict):
        rows = [location_data]
    elif isinstance(location_data, pd.DataFrame):
        rows = location_data.to_dict(orient='records')
    else:
        raise TypeError("location_data deve ser dict ou DataFrame")

    normalized_rows = []
    for row in rows:
        new_row = {}
        for k, v in row.items():
            # Garantir chave string para evitar alertas de tipagem
            sk = str(k)
            target = feature_synonyms.get(sk)
            if target is None:
                continue  # ignora silenciosamente
            new_row[target] = v
        normalized_rows.append(new_row)

    df = pd.DataFrame(normalized_rows)

    # Detectar faltantes
    missing = [f for f in expected_features if f not in df.columns]
    if missing:
        # Construir mapa inverso de sinônimos para sugerir alternativas
        inverse = {}
        for src, tgt in feature_synonyms.items():
            inverse.setdefault(tgt, set()).add(src)
        suggestions = []
        for feat in missing:
            alts = inverse.get(feat, [])
            if alts:
                suggestions.append(f"{feat}: tente {', '.join(sorted(alts))}")
            else:
                suggestions.append(f"{feat}: (sem sinônimos conhecidos)")
        raise ValueError(
            "As seguintes features obrigatórias estão faltando após normalização: "
            + ", ".join(missing)
            + "\nSugestões de preenchimento:\n  - " + "\n  - ".join(suggestions)
        )

    # Garantir ordem e tipos básicos (não forçamos casting agressivo aqui)
    df = df[expected_features].copy()

    # Inferência dinâmica de features numéricas se não fornecidas
    if numeric_features is None:
        inferred_numeric = set()
        for col in df.columns:
            # Heurística: se todos valores (non-null) forem numéricos ou tipo already number
            series = df[col]
            sample_non_null = series.dropna().head(5)
            if sample_non_null.empty:
                continue
            if all(isinstance(x, (int, float, np.integer, np.floating)) for x in sample_non_null):
                inferred_numeric.add(col)
        numeric_features = inferred_numeric if inferred_numeric else NUMERIC_FEATURES
    # Coerção numérica somente nas detectadas
    for col in numeric_features:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    # Checar NaNs em numéricas
    na_numeric = [c for c in numeric_features if c in df.columns and df[c].isna().any()]
    if na_numeric:
        raise ValueError(
            "Valores inválidos ou não numéricos para: " + ", ".join(na_numeric)
        )

    return df

def predict_location_quality(location_data, model_path='models/chilli_beans_location_predictor.joblib'):
    """
    Prediz a qualidade de uma localização para nova loja Chilli Beans.

    Args:
        location_data (dict or pd.DataFrame): Dados da localização com features:
            Numéricas: valor_medio, valor_std, valor_total, preco_medio, preco_std, 
                      total_clientes, variedade_produtos
            Categóricas: estado_principal, regiao_principal, tipo_loja, categoria_principal
        model_path (str): Caminho para o modelo treinado

    Returns:
        dict: Resultado da predição com probabilidade e recomendação
    """

    # Resolver e validar modelo
    model_full_path = resolve_model_path(model_path)
    model = joblib.load(model_full_path)

    # Determinar features reais do modelo e ajustar ordem global
    real_features = _infer_expected_from_model(model)
    # Inferir listas dinâmicas de numéricas/categóricas a partir do pipeline se possível
    dynamic_numeric = None
    dynamic_categorical = None
    try:
        if hasattr(model, 'named_steps') and 'preprocessor' in model.named_steps:
            pre = model.named_steps['preprocessor']
            if hasattr(pre, 'transformers_'):
                for name, trans, cols in pre.transformers_:
                    if name == 'num':
                        dynamic_numeric = set(cols)
                    elif name == 'cat':
                        dynamic_categorical = set(cols)
    except Exception:  # pragma: no cover
        pass

    # Construir dicionário de sinônimos invertido se necessário
    # (já mapeia agregados -> originais; se real_features não contém nomes agregados, permanece)
    expected_set = set(real_features)
    # Filtrar apenas sinônimos que resultam em nomes presentes no modelo
    adaptive_synonyms = {k: v for k, v in FEATURE_SYNONYMS.items() if v in expected_set}

    # Normalizar entrada (pode ser único dict ou DataFrame)
    df = normalize_input(location_data, expected_features=real_features, feature_synonyms=adaptive_synonyms, numeric_features=dynamic_numeric)

    # Verificar se o modelo é classificador (tem predict_proba) ou regressor (score contínuo)
    is_classifier = hasattr(model, 'predict_proba')

    raw_pred = model.predict(df)

    if is_classifier:
        # Probabilidade real da classe positiva
        proba = model.predict_proba(df)[:, 1]
        score_val = float(proba[0])
    else:
        # Modelo regressivo previsto para 'score' (0-100). Converter para escala 0-1.
        reg_value = float(raw_pred[0])
        # Bound defensivo
        reg_value_clamped = max(0.0, min(100.0, reg_value))
        score_val = reg_value_clamped / 100.0

    confidence = 'Alta' if abs(score_val - 0.5) > 0.3 else 'Média' if abs(score_val - 0.5) > 0.1 else 'Baixa'

    if score_val >= 0.7:
        recommendation = 'RECOMENDADO'
    elif score_val >= 0.3:
        recommendation = 'CUIDADO'
    else:
        recommendation = 'NÃO RECOMENDADO'

    is_good = score_val >= 0.5

    return {
        'is_good_location': bool(is_good),
        'probability': score_val,
        'confidence': confidence,
        'recommendation': recommendation,
        'model_path': str(model_full_path),
        'model_mode': 'classifier' if is_classifier else 'regressor'
    }

def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Predição de qualidade de localização para novas lojas Chilli Beans",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\nFormas de uso:\n"""
        )
    )
    parser.add_argument('--model', default='models/chilli_beans_location_predictor.joblib', help='Caminho para o modelo (.joblib)')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--json', help='String JSON com uma (ou lista de) localização(ões)')
    group.add_argument('--file', help='Arquivo .json ou .csv com localizações (linhas)')
    group.add_argument('--interactive', action='store_true', help='Modo interativo (pergunta feature por feature)')
    parser.add_argument('--show-features', action='store_true', help='Mostra features esperadas e sinônimos e sai')
    parser.add_argument('--prob-only', action='store_true', help='Mostra somente a probabilidade numérica')
    parser.add_argument('--output', help='Arquivo para salvar resultados + métricas (json ou csv)')
    parser.add_argument('--output-format', choices=['json', 'csv'], help='Formato forçado de saída (default: pela extensão)')
    parser.add_argument('--summary-only', action='store_true', help='Exporta apenas métricas agregadas (sem linhas individuais)')
    parser.add_argument('--validate', action='store_true', help='Somente validação de inputs (não realiza inferência do modelo)')
    return parser


def print_features(model_path=None):
    """Exibe features esperadas; se possível lê o modelo para mostrar ordem real."""
    real = EXPECTED_FEATURE_ORDER
    if model_path:
        try:
            mp = resolve_model_path(model_path)
            mdl = joblib.load(mp)
            real = _infer_expected_from_model(mdl)
            print(f"(Detectado automaticamente a partir do modelo: {mp})")
        except Exception as e:
            print(f"(Aviso: não foi possível detectar a partir do modelo: {e})")
    print("Features esperadas (ordem usada pelo modelo ou default):")
    for f in real:
        cat = 'CATEGÓRICA' if f in CATEGORICAL_FEATURES else 'NUMÉRICA'
        print(f"  - {f} ({cat})")
    print("\nSinônimos aceitos (-> destino canônico):")
    for src, tgt in sorted(FEATURE_SYNONYMS.items()):
        if src != tgt:
            print(f"  {src} -> {tgt}")


def interactive_input():
    print("Modo interativo. Pressione ENTER vazio para aceitar valor padrão (ou parar em categóricas).\n")
    data = {}
    for feat in EXPECTED_FEATURE_ORDER:
        if feat in NUMERIC_FEATURES:
            while True:
                raw = input(f"{feat} (numérico): ")
                try:
                    if raw.strip() == '':
                        raise ValueError("Valor obrigatório")
                    data[feat] = float(raw)
                    break
                except Exception:
                    print("Valor inválido, tente novamente.")
        else:
            raw = input(f"{feat} (categórico): ")
            if raw.strip() == '':
                print("Valor categórico vazio - abortando entrada interativa.")
                break
            data[feat] = raw.strip()
    return data


def compute_metrics(pred_rows):
    """Recebe lista de dicts com chaves: probability, is_good_location, confidence.
    Retorna métricas agregadas para análise rápida.
    """
    if not pred_rows:
        return {}
    probs = [r['probability'] for r in pred_rows]
    goods = [r['is_good_location'] for r in pred_rows]
    confidences = [r['confidence'] for r in pred_rows]
    recs = [r['recommendation'] for r in pred_rows]
    def pct(cond):
        n = sum(1 for x in goods if cond(x))
        return n / len(goods)
    conf_dist = {c: confidences.count(c) for c in sorted(set(confidences))}
    rec_dist = {c: recs.count(c) for c in sorted(set(recs))}
    metrics = {
        'total_items': len(pred_rows),
        'mean_probability': float(np.mean(probs)),
        'min_probability': float(np.min(probs)),
        'max_probability': float(np.max(probs)),
        'positive_rate': float(sum(goods) / len(goods)),
        'confidence_distribution': conf_dist,
        'recommendation_distribution': rec_dist
    }
    return metrics


def export_results(path, predictions, metrics, summary_only=False, forced_format=None):
    p = Path(path)
    if not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    fmt = forced_format
    if fmt is None:
        if p.suffix.lower() == '.json':
            fmt = 'json'
        elif p.suffix.lower() == '.csv':
            fmt = 'csv'
        else:
            fmt = 'json'
    if fmt == 'json':
        payload = {'metrics': metrics}
        if not summary_only:
            payload['predictions'] = predictions
        # Se existir variável global _LAST_ERRORS (injeção durante main), incluir
        try:
            from inspect import currentframe
            # acessar variável no frame anterior não é crítico; fallback silencioso
        except Exception:  # pragma: no cover
            pass
        if '_LAST_ERRORS' in globals():  # type: ignore[name-defined]
            payload['errors'] = globals()['_LAST_ERRORS']  # type: ignore[index]
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    elif fmt == 'csv':
        import csv
        if summary_only:
            # Escreve métricas chave=valor (flaten simples)
            flat = []
            for k, v in metrics.items():
                if isinstance(v, dict):
                    for sk, sv in v.items():
                        flat.append({'metric': f"{k}.{sk}", 'value': sv})
                else:
                    flat.append({'metric': k, 'value': v})
            with open(p, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['metric', 'value'])
                writer.writeheader()
                writer.writerows(flat)
        else:
            # Linhas individuais + no final uma linha por métrica (pode ser diferenciada pela coluna metric)
            fieldnames = sorted({k for r in predictions for k in r.keys()})
            with open(p, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(predictions)
            # metrics em arquivo separado
            with open(p.with_suffix(p.suffix + '.metrics.json'), 'w', encoding='utf-8') as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
    else:
        raise ValueError('Formato de saída não suportado: ' + fmt)
    return str(p.resolve())


def load_from_file(path: str):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() == '.json':
        with open(p, 'r', encoding='utf-8') as f:
            content = json.load(f)
        if isinstance(content, dict):
            return [content]
        elif isinstance(content, list):
            return content
        else:
            raise ValueError('JSON deve conter objeto ou lista de objetos')
    elif p.suffix.lower() == '.csv':
        df = pd.read_csv(p)
        return df.to_dict(orient='records')
    else:
        raise ValueError('Formato de arquivo não suportado (use .json ou .csv)')


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.show_features:
        # Se usuário informar --model, tentar extrair features reais
        print_features(args.model)
        return 0

    # Coleta de dados conforme modo
    rows = []
    if args.json:
        try:
            parsed = json.loads(args.json)
        except json.JSONDecodeError as e:
            print(f"JSON inválido: {e}")
            return 1
        if isinstance(parsed, dict):
            rows = [parsed]
        elif isinstance(parsed, list):
            rows = parsed
        else:
            print('JSON deve ser objeto ou lista de objetos')
            return 1
    elif args.file:
        try:
            rows = load_from_file(args.file)
        except Exception as e:
            print(f"Erro ao ler arquivo: {e}")
            return 1
    elif args.interactive:
        rows = [interactive_input()]
    else:
        # fallback exemplo
        rows = [{
            'valor_medio': 295.50,
            'valor_std': 180.25,
            'valor_total': 45000.0,
            'preco_medio': 310.75,
            'preco_std': 195.30,
            'estado_loja_<lambda>': 'SP',
            'regiao_cliente_<lambda>': 'METROPOLITANA DE SAO PAULO',
            'lojas_tipo_<lambda>': 'LOJA',
            'categoria_chilli_<lambda>': 'OCULOS',
            'total_clientes': 85,
            'variedade_produtos': 110
        }]

    # Processar cada linha
    results = []  # (input, output, error)
    prediction_rows = []  # para exportação
    line_errors = []  # lista de dicts de erros
    # Descobrir features reais do modelo antecipadamente (para validação correta)
    model_real_features = None
    adaptive_synonyms = FEATURE_SYNONYMS
    dynamic_numeric = None
    dynamic_categorical = None
    try:
        mp_temp = resolve_model_path(args.model)
        mdl_temp = joblib.load(mp_temp)
        model_real_features = _infer_expected_from_model(mdl_temp)
        # Filtrar sinônimos somente para features presentes no modelo
        feat_set = set(model_real_features)
        adaptive_synonyms = {k: v for k, v in FEATURE_SYNONYMS.items() if v in feat_set}
        # Extração dinâmica de tipos
        if hasattr(mdl_temp, 'named_steps') and 'preprocessor' in mdl_temp.named_steps:
            pre = mdl_temp.named_steps['preprocessor']
            if hasattr(pre, 'transformers_'):
                for name, trans, cols in pre.transformers_:
                    if name == 'num':
                        dynamic_numeric = set(cols)
                    elif name == 'cat':
                        dynamic_categorical = set(cols)
    except Exception:
        model_real_features = EXPECTED_FEATURE_ORDER
        adaptive_synonyms = FEATURE_SYNONYMS
        dynamic_numeric = None
        dynamic_categorical = None

    for row in rows:
        try:
            # Validação isolada primeiro (usando features do modelo se detectadas) + sinônimos adaptativos
            # (Debug removido para limpeza; pode-se reativar se necessário)
            norm_df_row = normalize_input(
                row,
                expected_features=model_real_features,
                feature_synonyms=adaptive_synonyms,
                numeric_features=dynamic_numeric
            ).iloc[0].to_dict()
            if args.validate:
                # Apenas armazenar normalização e seguir
                line_errors.append({'input': row, 'status': 'OK'})
                continue
            res = predict_location_quality(row, model_path=args.model)
            results.append((row, res, None))
            original_copy = {}
            for k in list(row.keys()):
                sk = str(k)
                try:
                    original_copy[sk] = row[k]  # type: ignore[index]
                except Exception:
                    original_copy[sk] = None
            normalized_copy = {f"norm_{k}": v for k, v in norm_df_row.items()}
            record = {**original_copy, **normalized_copy,
                      'probability': res['probability'],
                      'is_good_location': res['is_good_location'],
                      'confidence': res['confidence'],
                      'recommendation': res['recommendation']}
            prediction_rows.append(record)
        except Exception as e:
            results.append((row, None, e))
            line_errors.append({'input': row, 'error': str(e)})

    # Métricas agregadas (apenas das predições bem sucedidas)
    metrics = compute_metrics([
        {
            'probability': r['probability'],
            'is_good_location': r['is_good_location'],
            'confidence': r['confidence'],
            'recommendation': r['recommendation']
        } for (_, r, err) in results if r and not err
    ])

    # Saída no console
    if args.validate:
        print("=== RESULTADO DA VALIDAÇÃO ===")
        ok = [e for e in line_errors if e.get('status') == 'OK']
        errs = [e for e in line_errors if 'error' in e]
        print(f"Entradas válidas: {len(ok)} | Entradas inválidas: {len(errs)}")
        for e in errs:
            print("- Erro:", e['error'])
        # Exportar se desejado
        if args.output:
            globals()['_LAST_ERRORS'] = line_errors  # type: ignore[index]
            export_results(args.output, [], {}, summary_only=True, forced_format=args.output_format)
            print(f"Arquivo de validação exportado para: {args.output}")
        return 0

    for i, tpl in enumerate(results, start=1):
        inp, outp, err = tpl
        print("=" * 60)
        print(f"LOCALIZAÇÃO {i}")
        if err or outp is None:
            print(f"Erro: {err}")
            continue
        if not args.prob_only:
            print("Dados normalizados (após sinônimos):")
            try:
                norm_df = normalize_input(inp)
                print(norm_df.iloc[0].to_dict())
            except Exception:
                print("(Falha ao exibir dados normalizados)")
        print("Resultado da análise:")
        print(f"  Modelo: {outp['model_path']}")
        print(f"  Boa localização: {'Sim' if outp['is_good_location'] else 'Não'}")
        print(f"  Probabilidade: {outp['probability']:.1%}")
        if not args.prob_only:
            print(f"  Confiança: {outp['confidence']}")
            print(f"  Recomendação: {outp['recommendation']}")

    if metrics and not args.prob_only:
        print("-" * 60)
        print("MÉTRICAS AGREGADAS:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

    # Exportação se solicitada
    # Expor erros coletados globalmente para export_results
    globals()['_LAST_ERRORS'] = line_errors  # type: ignore[index]

    if args.output:
        try:
            out_path = export_results(
                args.output,
                prediction_rows,
                metrics,
                summary_only=args.summary_only,
                forced_format=args.output_format
            )
            print(f"\nResultados exportados para: {out_path}")
        except Exception as e:
            print(f"Falha ao exportar resultados: {e}")
            return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())
