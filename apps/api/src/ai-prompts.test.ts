import type {
  ExampleCatalogEntry,
  ModelDefinition,
} from "@uncertaintycat/contracts";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import {
  MODEL_UNDERSTANDING_STRUCTURED_SYSTEM_PROMPT,
  MAX_MODEL_EQUATION_SOURCE_CHARACTERS,
  modelUnderstandingPrompt,
  modelUnderstandingSectionsSchema,
  modelUnderstandingValidationIssues,
  referenceModelContext,
  renderStructuredModelUnderstanding,
  reportChatSystemPrompt,
  REPORT_CHAT_SYSTEM_PROMPT,
  validModelUnderstanding,
  verifyReportAnswer,
} from "./ai-prompts";

function definition(
  sourceKind: "python" | "builder" | "example",
  builderSpec?: Record<string, unknown>,
  sourceHash = "beam-hash",
) {
  return {
    builderSpec,
    modelVersion: {
      sourceKind,
      sourceHash,
      metadata: {},
    },
  } as Pick<ModelDefinition, "builderSpec" | "modelVersion">;
}

const catalog: readonly ExampleCatalogEntry[] = [
  {
    id: "beam",
    title: "Beam deflection",
    filename: "Beam.py",
    domain: "Structural mechanics",
    inputDimension: 4,
    outputDimension: 1,
    summary: "Beam deflection under uncertainty.",
    difficulty: "introductory",
    suggestedAnalyses: ["monte_carlo"],
    equations: [
      { outputName: "Y", latex: "Y = \\frac{F L^{3}}{3 E I}" },
    ],
    source: "source",
    sha256: "beam-hash",
  },
  {
    id: "tube_deflection",
    title: "Tube deflection",
    filename: "Tube_Deflection.py",
    domain: "Structural mechanics",
    inputDimension: 6,
    outputDimension: 1,
    summary: "Tube deflection under uncertain loading and geometry.",
    difficulty: "intermediate",
    suggestedAnalyses: ["monte_carlo"],
    equations: [
      {
        outputName: "Second moment of area",
        latex: "I = \\frac{\\pi}{32}\\left(D_e^4-d_i^4\\right)",
      },
      {
        outputName: "Deflection",
        latex: "y = -\\frac{F a^2 \\left(L-a\\right)^2}{3 E L I}",
      },
    ],
    source: "source",
    sha256: "tube-hash",
  },
];

describe("AI response contracts", () => {
  it("provides bounded public reference context alongside the private equation task", () => {
    const target = definition("example");
    expect(referenceModelContext(target, catalog)).toMatchObject({
      title: "Beam deflection",
      domain: "Structural mechanics",
    });
    expect(MODEL_UNDERSTANDING_STRUCTURED_SYSTEM_PROMPT).toContain(
      "Populate every field in the response schema",
    );
    expect(referenceModelContext(target, catalog)).not.toHaveProperty(
      "equations",
    );
  });

  it("recognizes a second reference without exposing its governing equations", () => {
    const target = definition("example", undefined, "tube-hash");
    const context = referenceModelContext(target, catalog);
    expect(context?.title).toBe("Tube deflection");
    expect(context).not.toHaveProperty("equations");
  });

  it("accepts only a brief with rendered equation evidence before its overview", () => {
    const complete = `### Interpreted model equation

$$y=x^2$$

_AI-interpreted from the authenticated Python definition; verify against the source before engineering use._

### Model overview
Overview.
### Input uncertainty
Inputs.
### Dependence and propagation
Dependence.
### Validated pilot behaviour
Pilot.
### Questions to confirm
Questions.`;
    expect(validModelUnderstanding(complete)).toBe(true);
    expect(validModelUnderstanding(complete.replace("$$y=x^2$$", "y=x^2"))).toBe(
      false,
    );
    expect(
      validModelUnderstanding(
        complete.replace(
          "_AI-interpreted from the authenticated Python definition; verify against the source before engineering use._",
          "",
        ),
      ),
    ).toBe(false);
  });

  it("rejects structurally unsafe equation output before persistence", () => {
    const template = (equation: string) => `### Interpreted model equation

$$${equation}$$

_AI-interpreted from the authenticated Python definition; verify against the source before engineering use._

### Model overview
Overview.
### Input uncertainty
Inputs.
### Dependence and propagation
Dependence.
### Validated pilot behaviour
Pilot.
### Questions to confirm
Questions.`;
    expect(modelUnderstandingValidationIssues(template("y=x^{2"))).toContain(
      "unbalanced_equation_braces",
    );
    expect(modelUnderstandingValidationIssues(template("y=x,\\qquadH=x"))).toContain(
      "joined_latex_control_word",
    );
    expect(
      modelUnderstandingValidationIssues(
        template(String.raw`P=\text{gravity}\v`),
      ),
    ).toContain("unrenderable_equation");
    expect(modelUnderstandingValidationIssues(`\`\`\`markdown\n${template("y=x")}\n\`\`\``)).toContain(
      "code_fence_not_allowed",
    );
    expect(validModelUnderstanding(template("y=x,\\qquad H=x"))).toBe(true);
  });

  it("renders strict structured output into stable validated Markdown", () => {
    const rendered = renderStructuredModelUnderstanding({
      equations: [
        {
          latex: "$$P=\\frac{1}{2}\\rho C_d A v^3+\\qquadH$$",
          limitation: "The result is defined by an implicit balance.",
        },
      ],
      modelOverview: "### Model overview\nAn eight-input mapping.",
      inputUncertainty: ["Power — Uniform with supplied moments."],
      dependenceAndPropagation: "The inputs are independent.",
      validatedPilotBehaviour: "The small validation pilot executed successfully.",
      questionsToConfirm: ["Which physical units apply?"],
    });

    expect(rendered).toContain("$$P=\\frac{1}{2}\\rho C_d A v^3+\\qquad H$$");
    expect(rendered).not.toContain("### Model overview\nAn eight-input mapping.\n\n### Model overview");
    expect(rendered).toContain(
      "_AI-interpreted from the authenticated Python definition; verify against the source before engineering use._",
    );
    expect(modelUnderstandingValidationIssues(rendered)).toEqual([]);
  });

  it("replaces non-renderable AI equations with validated equation metadata", () => {
    const rendered = renderStructuredModelUnderstanding(
      {
        equations: [
          {
            latex: String.raw`P=\text{gravity}\v`,
            limitation: "The speed is solved implicitly.",
          },
        ],
        modelOverview: "An eight-input cycling-speed mapping.",
        inputUncertainty: ["Power uses the supplied distribution."],
        dependenceAndPropagation: "The supplied copula is independent.",
        validatedPilotBehaviour: "The small validation pilot executed.",
        questionsToConfirm: ["Which units apply?"],
      },
      [
        {
          output_name: "Cycling speed",
          latex: String.raw`P_r=\frac{1}{2}\rho C_d A_f v^3+C_{rr}mgv`,
          representation: "closed_form",
        },
      ],
    );

    expect(rendered).toContain(
      String.raw`$$P_r=\frac{1}{2}\rho C_d A_f v^3+C_{rr}mgv$$`,
    );
    expect(rendered).not.toContain(String.raw`\text{gravity}\v`);
    expect(modelUnderstandingValidationIssues(rendered)).toEqual([]);
  });

  it("exposes a OpenAI strict-mode-compatible required object schema", () => {
    const jsonSchema = z.toJSONSchema(modelUnderstandingSectionsSchema) as {
      additionalProperties?: boolean;
      properties?: Record<string, unknown>;
      required?: string[];
    };
    expect(jsonSchema.additionalProperties).toBe(false);
    expect(jsonSchema.required).toEqual(
      expect.arrayContaining([
        "equations",
        "modelOverview",
        "inputUncertainty",
        "dependenceAndPropagation",
        "validatedPilotBehaviour",
        "questionsToConfirm",
      ]),
    );
    expect(jsonSchema.required).toHaveLength(
      Object.keys(jsonSchema.properties ?? {}).length,
    );
  });

  it("bounds authenticated source in the equation prompt without adding report data", () => {
    const source = "x".repeat(MAX_MODEL_EQUATION_SOURCE_CHARACTERS + 25);
    const target = {
      ...definition("python"),
      source,
    } as ModelDefinition;
    target.modelVersion.metadata = {
      input_dimension: 1,
      output_dimension: 1,
      inputs: [],
      outputs: [],
    } as unknown as ModelDefinition["modelVersion"]["metadata"];
    const prompt = JSON.parse(modelUnderstandingPrompt(target)) as Record<
      string,
      unknown
    >;
    expect(prompt.pythonModelSource).toBe(
      source.slice(0, MAX_MODEL_EQUATION_SOURCE_CHARACTERS),
    );
    expect(prompt.pythonModelSourceTruncated).toBe(true);
    expect(prompt).not.toHaveProperty("report");
    expect(prompt).not.toHaveProperty("conversation");

  });

  it("requires report chat to answer with values rather than field paths", () => {
    expect(REPORT_CHAT_SYSTEM_PROMPT).toContain(
      "Lead with the actual stored answer",
    );
    expect(REPORT_CHAT_SYSTEM_PROMPT).toContain(
      "never substitutes for the stored value",
    );
    expect(REPORT_CHAT_SYSTEM_PROMPT).toContain(
      "Never equate correlation with global sensitivity",
    );
    expect(REPORT_CHAT_SYSTEM_PROMPT).toContain(
      "ANCOVA physical and correlation contributions are first-order variance contributions",
    );
    expect(REPORT_CHAT_SYSTEM_PROMPT).toContain(
      "Never call them exact confidence guarantees",
    );
    expect(REPORT_CHAT_SYSTEM_PROMPT).toContain(
      "[analysis.fact:eda.y0.strongest_linear_input]",
    );
    expect(REPORT_CHAT_SYSTEM_PROMPT).toContain(
      "Never claim an analysis or sensitivity result is absent",
    );
    const prompt = reportChatSystemPrompt([
      { analysis: "sobol", status: "succeeded" },
      { analysis: "taylor", status: "succeeded" },
    ]);
    expect(prompt).toContain('"analysis":"sobol","status":"succeeded"');
    expect(prompt).toContain('"analysis":"taylor","status":"succeeded"');
  });

  it("requires every grounded report citation to have been read in the current turn", () => {
    const observed = new Set(["analysis.metric:sobol.model_evaluations"]);
    expect(verifyReportAnswer({
      status: "grounded",
      answer: "OpenTURNS evaluated 4,096 points. [analysis.metric:sobol.model_evaluations]",
    }, observed)).toContain("4,096");
    expect(() => verifyReportAnswer({
      status: "grounded",
      answer: "[analysis.metric:sobol.model_evaluations] [analysis.table:sobol.indices]",
    }, observed)).toThrow(/Report evidence verification/);
    expect(() => verifyReportAnswer({ status: "grounded", answer: "42" }, observed)).toThrow();
    expect(verifyReportAnswer({ status: "missing_evidence", answer: "Unverified 42" }, observed))
      .toBe("The stored report does not contain the evidence needed to answer this question.");
  });
});
