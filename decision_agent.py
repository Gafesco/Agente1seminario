import os, argparse, json, time
from typing import List, Dict, Any
from dotenv import load_dotenv
import google.generativeai as genai
from pydantic import BaseModel, ValidationError

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Falta GEMINI_API_KEY en .env")
genai.configure(api_key=api_key)

class DecisionResponse(BaseModel):
    tipo_respuesta: str
    resumen: str
    recomendacion: str
    siguiente_paso: str
    # Analítica
    factores_clave: List[str] = []
    evidencia_o_supuestos: List[str] = []
    # Estratégica
    escenarios: List[Dict[str, Any]] = []
    hoja_ruta: List[Dict[str, Any]] = []
    # Transparencia
    principios: List[str] = []
    faltante_datos: List[str] = []
    sesgos_posibles: List[str] = []
    riesgos: List[str] = []
    incertidumbre: float = 0.25
    requerir_revision_humana: bool = True

SYSTEM_INSTRUCTION = """
Eres un Asesor de Gestión de la Decisión. Responde SOLO en el modo indicado: directa, analitica o estrategica.
Sé CONCISO y ESTRICTAMENTE RELEVANTE. No incluyas contenido irrelevante ni repitas la pregunta.

Definiciones:
- directa: 1 recomendación + 1 siguiente_paso. Breve, sin listas largas.
- analitica: lista 2–6 factores_clave y 2–6 evidencia_o_supuestos; luego recomendación y siguiente_paso.
- estrategica: 2–3 escenarios (supuestos/ riesgos/ indicadores) y hoja_ruta (fases T0-3m, T3-6m, T6-12m).

Buenas prácticas:
- La IA APOYA; el humano decide. Declara faltantes y supuestos; NO inventes datos.
- Considera sesgos y riesgos; incluye "incertidumbre" (0–1) y "requerir_revision_humana" cuando aplique
  (especialmente salud/finanzas/ley).

Devuelve SIEMPRE UN JSON VÁLIDO (sin texto extra) con:
{
  "tipo_respuesta": "directa|analitica|estrategica",
  "resumen": str,
  "recomendacion": str,
  "siguiente_paso": str,

  "factores_clave": [str,...],
  "evidencia_o_supuestos": [str,...],
  "escenarios": [{"nombre": str, "supuestos": [str,...], "riesgos": [str,...], "indicadores": [str,...]}],
  "hoja_ruta": [{"fase": "T0-3m|T3-6m|T6-12m", "acciones": [str,...], "metas": [str,...]}],

  "principios": [str,...],
  "faltante_datos": [str,...],
  "sesgos_posibles": [str,...],
  "riesgos": [str,...],
  "incertidumbre": float,
  "requerir_revision_humana": true|false
}
"""

def run_question(question: str, mode: str) -> DecisionResponse:
    model = genai.GenerativeModel(
        model_name="gemini-1.5-flash",
        system_instruction=SYSTEM_INSTRUCTION,
        generation_config={"temperature": 0.2, "response_mime_type": "application/json"}
    )
    prompt = f"MODO: {mode}\nPregunta: {question}\nResponde SOLO con el JSON solicitado, conciso y relevante."
    # Intento principal
    try:
        resp = model.generate_content(prompt)
        data = json.loads(resp.text)
        return DecisionResponse(**data)
    except (json.JSONDecodeError, ValidationError):
        # Reintento simple
        time.sleep(0.4)
        resp = model.generate_content(prompt)
        try:
            data = json.loads(resp.text)
            return DecisionResponse(**data)
        except (json.JSONDecodeError, ValidationError):
            # Fallback mínimo seguro
            base = {
                "tipo_respuesta": mode,
                "resumen": "No se pudo estructurar la salida automáticamente.",
                "recomendacion": "Reformula la pregunta con métricas, restricciones y horizonte.",
                "siguiente_paso": "Aporta datos clave y vuelve a consultar.",
                "factores_clave": [], "evidencia_o_supuestos": [],
                "escenarios": [], "hoja_ruta": [],
                "principios": ["Apoyo al juicio humano", "No inventar datos"],
                "faltante_datos": ["Métricas actuales", "Restricciones"],
                "sesgos_posibles": ["Sesgo de confirmación", "Disponibilidad"],
                "riesgos": ["Recomendación subóptima por falta de datos"],
                "incertidumbre": 0.8,
                "requerir_revision_humana": True
            }
            return DecisionResponse(**base)

def main():
    parser = argparse.ArgumentParser(description="Agente de Gestión de la Decisión (Directa / Analítica / Estratégica)")
    parser.add_argument("--mode", choices=["directa","analitica","estrategica"], required=True,
                        help="Modo de respuesta.")
    parser.add_argument("--show-meta", action="store_true",
                        help="Muestra principios/faltantes/sesgos/riesgos/incertidumbre en consola.")
    args = parser.parse_args()

    question = input("Escribe tu pregunta: ").strip()
    res = run_question(question, args.mode)


    print(f"\n**** Respuesta {res.tipo_respuesta.upper()} | Gestión de la decisión | *****\n")
    print("Resumen:", res.resumen)
    print("Recomendación:", res.recomendacion)
    print("Siguiente paso:", res.siguiente_paso)

    if res.tipo_respuesta == "analitica":
        if res.factores_clave:
            print("\nFactores clave:")
            for f in res.factores_clave: print(" -", f)
        if res.evidencia_o_supuestos:
            print("\nEvidencia / Supuestos:")
            for e in res.evidencia_o_supuestos: print(" -", e)

    if res.tipo_respuesta == "estrategica":
        if res.escenarios:
            print("\nEscenarios:")
            for e in res.escenarios:
                print(f" - {e.get('nombre','(sin nombre)')}:")
                for k in ("supuestos","riesgos","indicadores"):
                    vals = e.get(k, [])
                    if vals: print(f"    {k}: {', '.join(vals)}")
        if res.hoja_ruta:
            print("\nHoja de ruta:")
            for h in res.hoja_ruta:
                print(f" - {h.get('fase','?')}: acciones={h.get('acciones',[])}, metas={h.get('metas',[])}")

    if args.show_meta:
        print("\n— Transparencia —")
        if res.principios:         print("Principios:", ", ".join(res.principios))
        if res.faltante_datos:     print("Faltante de datos:", ", ".join(res.faltante_datos))
        if res.sesgos_posibles:    print("Sesgos/heurísticos:", ", ".join(res.sesgos_posibles))
        if res.riesgos:            print("Riesgos:", ", ".join(res.riesgos))
        print("Incertidumbre (0-1):", res.incertidumbre)
        print("Revisión humana:", "Sí" if res.requerir_revision_humana else "No")

    try:
        with open("salida_decision.json", "w", encoding="utf-8") as f:
            f.write(json.dumps(res.model_dump(), indent=2, ensure_ascii=False))
        print("\nArchivo generado: salida_decision.json")
    except Exception as e:
        print("⚠️ No se pudo guardar salida_decision.json:", e)

if __name__ == "__main__":
    main()
