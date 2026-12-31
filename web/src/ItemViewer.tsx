import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, hub } from "./api";
import { postClasses } from "./AddClasses";
import {
  type Flagged,
  type ItemDetail,
  type ItemPage,
  type PredictionRun,
  type LabelSetView,
  SET_STATE_LABEL,
  type SetState,
  type LabelClass,
  type Revision,
  SPLIT_LABEL,
  STATE_LABEL,
  bytesLabel,
  classColor,
  keypointsOf,
  runName,
} from "./catalogTypes";
import {
  type Box,
  ClassPicker,
  EditLayer,
  KeypointList,
  type Pt,
  keypointList,
  moveShape,
  outlineOf,
  polygonShape,
  withKeypoints,
} from "./LabelEditor";
import { PartEnd, askReason } from "./PartEnd";
import { followLabels, foundState, iou, nowLabelled } from "./foundLabels";
import { NO_CLASS, PLACE_COLOR, PLACE_NAME, Places, isPlace, labelsOf, placeChanges, placeClass, placesOf, toPlace, together } from "./Hidden";
import { withWa } from "./josa";
import { CHANGE_LABEL, diffLabels } from "./labelDiff";
import { heldBy, keyOf, typingIn } from "./keys";
import { type FitFound, FitLines, FitTag, fitFound } from "./FitCheck";
import { type Offer, allOffers, firstOffers, hasIt, offersOf, sidesOff, withBox } from "./modelBox";
import { type RunBasis, RunFound } from "./RunFound";
import { useRunFound } from "./useRunFound";
import { leaving } from "./leave";
import { Icon, useDialogFocus, useUnsaved } from "./ui";

interface Props {
  releaseId: string;
  /** Query string of the grid's filters, so "next" follows the same list. */
  filterQuery: string;
  start: number;
  total: number;
  onClose: () => void;
  /** Colour of a class: the one picked in the classes tab, or the automatic one. */
  colorOf?: (id: number) => string;
  /** This version's classes: labels of other versions are matched to them by name. */
  classes?: LabelClass[];
  /** The project's task: what follows a box (an outline for segmentation, keypoints for pose). */
  task?: string;
  /** Labels were saved into the work in progress: the screen behind looks again. */
  onSaved?: () => void;
  /** An evaluation the images are sorted by: its model's predictions are shown over each image. */
  checkOp?: string;
  /** A model run whose predictions the grid lays over the thumbnails: shown over the image from the start. */
  predictionRun?: string;
  /** A run whose boxes the labels can take (모델 박스로) also while it is not laid over the image: 검수's basis. */
  atHand?: string;
  /** A part of a labeling set opened to label (fixing from the start) or to review. */
  labeling?: LabelingMode;
  /** Opened from a label check (검수): its name; the labels it flagged are marked on the image. */
  qaTitle?: string;
  /** The check in play (a rule's id, or extra / missed of a model): what "문제 없음" is kept for. */
  qaCheck?: string;
  /** The images are the ones someone judged right: the viewer offers to count each again. */
  qaLetBe?: boolean;
  /** Several checks picked (검수): each one's name, by "rule:<check>" / "model:<mistake>" (an image's ``qa_by``). */
  qaTitles?: Record<string, string>;
  /** The basis is an 오토라벨 run (검수): what it found on each image is gone through here. */
  run?: RunBasis;
}

/** What one check found on the image: labels (indices into this version's labels) or the model's own boxes. */
type QaGroup = { key: string; check: string; title: string } & Flagged;
/** 박스가 어긋난 라벨: a label and the model's box of the same object. */
type BoxPair = { key: string; i: number; b: number[]; score: number; iou: number; inside: number; covers: boolean; open: boolean; n: number; fit?: FitFound };
/** The checks that hold a model's predictions against the labels: each says what it found there. */
const MODEL_CHECKS = ["extra", "missed", "reclass", "shifted", "fit"] as const;

export interface LabelingMode {
  setId: string;
  part: number;
  mode: "label" | "review";
  review: boolean;
  name: string;
  instructions: string;
  autolabel?: boolean; // the set's 오토라벨 is done: an image not labelled yet starts from the model's labels
}

interface Saved {
  release_id: string;
  revision_id: number;
  state: string;
  box_count: number;
  edited: number;
  set?: { item_id: number; state: SetState }; // saved as part of a labeling set
}

/** Where a label revision came from, in words: "import:coco v1" → "가져오기 · coco v1". */
function sourceLabel(source: string): string {
  if (source.startsWith("tidy:"))
    return `${source.includes(":fit-") ? "모델 박스로 한 번에 바꿈" : "겹친 박스 한 번에 정리"} · ${source.slice(5, source.lastIndexOf(":"))}`;
  const [kind, ...rest] = source.split(":");
  const what = rest.join(":");
  const words: Record<string, string> = {
    import: "가져오기",
    classes: "클래스 변경",
    human: "사람이 고침",
    autolabel: "자동 라벨",
    model: "모델이 그림 (오토라벨)",
  };
  return words[kind] ? (what ? `${words[kind]} · ${what}` : words[kind]) : source;
}

// Up to three runs' predictions over an image at once: each its letter and dash (the class colour stays the class's).
interface RunStyle {
  letter: string;
  dash: string;
}
const RUN_STYLES: RunStyle[] = [
  { letter: "A", dash: "6 4" },
  { letter: "B", dash: "2 3" },
  { letter: "C", dash: "12 4 2 4" },
];
const RUNS_KEY = "badamoa.predictionRuns"; // + the version: the runs picked to lay over its images
const SCORE_KEY = "badamoa.predictionScore";

function remember(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* not remembered */
  }
}

function rememberedRuns(releaseId: string): string[] {
  try {
    const kept = JSON.parse(localStorage.getItem(`${RUNS_KEY}.${releaseId}`) ?? "[]");
    return Array.isArray(kept) ? kept.filter((v) => typeof v === "string").slice(0, RUN_STYLES.length) : [];
  } catch {
    return [];
  }
}

function rememberedScore(): number {
  try {
    const kept = Number(localStorage.getItem(SCORE_KEY));
    return Number.isFinite(kept) && kept >= 0 && kept < 1 && localStorage.getItem(SCORE_KEY) !== null ? kept : 0.25;
  } catch {
    return 0.25;
  }
}

const UNSAVED = "저장하지 않은 고친 내용이 있습니다. 버리고 닫을까요?";

/** Someone else saved this image while it was being fixed here: their labels, laid over one's own to choose. */
interface Theirs {
  item: ItemDetail; // the image as it is now
  boxes: Box[]; // their labels and places, as the editor holds them
  who: string;
}

const lacks = (places: number[][], b: number[]) => placeChanges(places, [b]).added > 0;

/** Two sets of labels and places against each other: what only one's own has, what only theirs has. */
function versus(mine: Box[], other: Box[]) {
  const [a, b] = [labelsOf(mine), labelsOf(other)];
  const [p, q] = [mine.filter(isPlace), other.filter(isPlace)];
  const d = diffLabels(a, b);
  const [ownPlaces, theirPlaces] = [p.filter((x) => lacks(q, x)), q.filter((x) => lacks(p, x))];
  return {
    mine: [...[...d.removed, ...d.moved.map(([i]) => i), ...d.reclassed.map(([i]) => i)].map((i) => a[i]), ...ownPlaces],
    theirs: [...[...d.added, ...d.moved.map(([, j]) => j), ...d.reclassed.map(([, j]) => j)].map((j) => b[j]), ...theirPlaces],
    onlyMine: d.removed.length + ownPlaces.length,
    onlyTheirs: d.added.length + theirPlaces.length,
    moved: d.moved.length,
    reclassed: d.reclassed.length,
    same: a.length - d.removed.length - d.moved.length - d.reclassed.length + (p.length - ownPlaces.length),
  };
}

const copy = (boxes: Box[]) => boxes.map((b) => [...b]);

/** An image's labels and places as fixing starts from them: the work in progress's, or this version's. */
const labelsToFix = (item: ItemDetail): Box[] => {
  const rev = item.revisions.find((r) => r.id === item.edit.revision_id);
  return together(copy(rev?.boxes ?? []), rev?.hidden ?? []);
};

const MAX_ZOOM = 16;

/** Full-screen item view: labels over the image, label revisions (one or two side by side), where else the image is used.
 * The mouse wheel zooms (at the pointer) and a drag moves the zoomed image. "라벨 고치기" (E) turns the same screen
 * into an editor for boxes, outlines (segmentation), keypoints (pose) or the class (classification); what is saved
 * lands in the dataset's work in progress. */
export function ItemViewer({
  releaseId,
  filterQuery,
  start,
  total,
  onClose,
  colorOf = classColor,
  classes: versionClasses = [],
  task = "detect",
  onSaved,
  checkOp,
  predictionRun,
  atHand,
  labeling,
  qaTitle,
  qaCheck,
  qaLetBe = false,
  qaTitles,
  run,
}: Props) {
  const [index, setIndex] = useState(start);
  const [reloads, setReloads] = useState(0); // the list changed under the same index: load it again
  const [item, setItem] = useState<ItemDetail | null>(null);
  // to label with: the work in progress may have more classes than the version open
  const classes = item?.edit.allowed && item.edit.classes ? item.edit.classes : versionClasses;
  const [error, setError] = useState<string | null>(null);
  const [revisionId, setRevisionId] = useState<number | null>(null);
  const [compareId, setCompareId] = useState<number | null>(null);
  const [showLabels, setShowLabels] = useState(true);
  const [showNames, setShowNames] = useState(true);
  const [fill, setFill] = useState(false);
  const [onlyHere, setOnlyHere] = useState(false);
  const [hidden, setHidden] = useState<Set<string>>(new Set()); // class names
  const [prefilled, setPrefilled] = useState<{ item: number; n: number; model: string } | null>(null); // from 오토라벨
  const [hiddenBoxes, setHiddenBoxes] = useState<Set<string>>(new Set()); // single labels turned off: "revision:index"
  const [hoverBox, setHoverBox] = useState<number | null>(null); // the label pointed at in the list
  const [focusBox, setFocusBox] = useState<number | null>(null); // the label picked in the list: the others dim
  const [full, setFull] = useState<"loading" | "ok" | "error">("loading"); // the original image
  const stageRef = useRef<HTMLDivElement>(null);
  const [stage, setStage] = useState({ w: 0, h: 0 });

  // ---- a labeling set's part: this image's state in it, and how far the part got
  const [inSet, setInSet] = useState<{ state: SetState; note: string } | null>(null);
  // what the checks in play found here, one group each (one check: one group): labels (indices), or for 라벨이 없는
  // 물체 the model's own boxes and how sure it was
  const [groups, setGroups] = useState<QaGroup[]>([]);
  // the labels those indices are of: the image's as it was opened (``revision``), whatever is done to it since
  const [foundOn, setFoundOn] = useState<{ revision: number | null; boxes: Box[] }>({ revision: null, boxes: [] });
  const [letBe, setLetBe] = useState<{ note: string; by: string | null; at: string } | null>(null); // "문제 없음"
  const [letBeNote, setLetBeNote] = useState("");
  const [judging, setJudging] = useState(false);
  const [progress, setProgress] = useState<{ size: number; states: Record<SetState, number> } | null>(null);
  const [ended, setEnded] = useState<number | null>(null); // the part's last image, done: what comes next is asked
  const refreshProgress = async () => {
    if (!labeling) return;
    try {
      const view = await api<LabelSetView>(`/label-sets/${labeling.setId}`);
      const part = view.part_list.find((p) => p.part === labeling.part);
      if (part) setProgress({ size: part.size, states: part.states });
    } catch {
      /* the counts wait for the next action */
    }
  };
  useEffect(() => {
    void refreshProgress();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [labeling?.setId, labeling?.part]);

  // ---- what models predicted for this image: every evaluation and 오토라벨 run that did. Up to three are laid
  // over the labels at once, each with its own letter and dash; the choice stays from image to image.
  const [runs, setRuns] = useState<PredictionRun[] | null>(null);
  const [shownRuns, setShownRuns] = useState<string[]>(() => {
    const kept = rememberedRuns(releaseId);
    const first = [checkOp, predictionRun].filter((id): id is string => Boolean(id));
    return [...first, ...kept.filter((id) => !first.includes(id))].slice(0, RUN_STYLES.length);
  });
  const [minScore, setMinScore] = useState<number>(rememberedScore);
  const [showPred, setShowPred] = useState(true);
  const [showFlagged, setShowFlagged] = useState(true); // 검수's frames round the labels it flagged (Q)
  // single frames turned off, and the one pointed at in the 검수 list: "<group>:l:<label index>" / "<group>:p:<n>"
  const [framesOff, setFramesOff] = useState<Set<string>>(new Set());
  const [hoverFrame, setHoverFrame] = useState<string | null>(null);
  // a prediction pointed at in "지금 라벨에 없는 예측": where it is ([class, cx, cy, w, h] and a tag)
  const [hoverMissing, setHoverMissing] = useState<{ box: number[]; tag: string } | null>(null);
  const [showPlaces, setShowPlaces] = useState(true); // places to hide from trainings, hatched grey
  const [showDiff, setShowDiff] = useState(!run); // what the work in progress changed, over the image

  // ---- zoom: 1 fits the image; pan is where the zoomed image sits inside its frame (screen pixels)
  const [zoom, setZoomState] = useState(1);
  const [pan, setPanState] = useState<Pt>([0, 0]);
  // The newest zoom and pan at once: wheel events can come faster than the screen redraws.
  const view = useRef<{ zoom: number; pan: Pt }>({ zoom: 1, pan: [0, 0] });
  const setZoom = (z: number) => {
    view.current.zoom = z;
    setZoomState(z);
  };
  const setPan = (p: Pt) => {
    view.current.pan = p;
    setPanState(p);
  };
  const [space, setSpace] = useState(false); // held: a drag moves the image, even while fixing
  const panning = useRef<{ x: number; y: number; from: Pt } | null>(null);
  const [grabbing, setGrabbing] = useState(false);

  // ---- fixing labels
  const [editing, setEditing] = useState(labeling?.mode === "label"); // labeling: fixing from the first image
  const editingRef = useRef(false);
  editingRef.current = editing;
  const [boxes, setBoxes] = useState<Box[]>([]);
  const [baseline, setBaseline] = useState("[]"); // the labels the fix started from, to tell unsaved changes
  const [undo, setUndo] = useState<Box[][]>([]);
  const [redo, setRedo] = useState<Box[][]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [point, setPoint] = useState<number | null>(null); // outline corner or keypoint of the selected label
  const [drawing, setDrawing] = useState(false);
  const [hiding, setHiding] = useState(false); // while drawing: what is drawn is a place to hide
  const [sketch, setSketch] = useState<Pt[]>([]); // corners of an outline being drawn
  const [placing, setPlacing] = useState<number | null>(null); // pose: the keypoint the next click places
  const [drawClass, setDrawClass] = useState<number>(classes[0]?.id ?? 0);
  const [saving, setSaving] = useState(false);
  const [note, setNote] = useState<{ kind: "saved" | "error" | "away"; text: string } | null>(null);
  const [theirs, setTheirs] = useState<Theirs | null>(null);
  const bothPanel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    bothPanel.current?.scrollIntoView({ block: "nearest" }); // (newer browsers answer with a promise: not a clean-up)
  }, [theirs]);
  const clip = useRef<Box | null>(null);
  const dirty = editing && JSON.stringify(boxes) !== baseline;
  const unsaved = dirty || (editing && sketch.length > 0); // an outline half drawn is work too
  // Back closes only this view (the list behind it stays as it is); every way out asks while something is unsaved.
  const frame = useRef<HTMLDivElement>(null);
  useDialogFocus(frame, false);
  const closing = useRef(onClose);
  closing.current = onClose;
  useEffect(() => leaving.layer(() => closing.current()), []);
  useUnsaved(() => unsaved, UNSAVED);
  // classes added since someone last looked at this image: whether they are in it nobody has said
  const startRevision = item?.revisions.find((r) => r.id === item.edit.revision_id);
  const looked = startRevision?.labelled_classes ?? [];
  const unseen =
    startRevision && startRevision.state !== "unlabelled" && (looked.length > 0 || startRevision.state === "labelled")
      ? classes.filter((c) => !looked.includes(c.name))
      : [];
  const shapes = task !== "classify"; // labels with a place in the image (not a class for the whole image)
  const kind = task === "segment" ? "outline" : task === "pose" ? "pose" : "box";
  // Labels and places to hide are fixed side by side (``boxes`` holds both, a place under a class of its own).
  const labels = useMemo(() => labelsOf(boxes), [boxes]);
  const places = useMemo(() => boxes.filter(isPlace), [boxes]);
  const colorHere = (cls: number) => (isPlace([cls]) ? PLACE_COLOR : colorOf(cls));
  const keypointNames = (cls: number) => classes.find((c) => c.id === cls)?.keypoints ?? [];

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => setStage({ w: el.clientWidth - 32, h: el.clientHeight - 84 }); // padding and nav bar
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // 오토라벨: an image nobody labelled yet starts from what the model drew (above the set's lowest confidence).
  useEffect(() => {
    if (!labeling?.autolabel || !editing || !item || prefilled?.item === item.id) return;
    const start = item.revisions.find((r) => r.id === item.edit.revision_id);
    if ((start && start.state !== "unlabelled") || labels.length > 0) return;
    let live = true;
    api<{ model: { name: string; version: number } | null; labels: number[][] }>(
      `/label-sets/${labeling.setId}/items/${item.id}/autolabel`,
    )
      .then((found) => {
        if (!live || found.labels.length === 0) return;
        setBoxes((now) => [...(found.labels as Box[]), ...now.filter(isPlace)]);
        setPrefilled({ item: item.id, n: found.labels.length, model: found.model ? `${found.model.name} v${found.model.version}` : "모델" });
      })
      .catch(() => {
        /* no predictions for this image: start empty */
      });
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [labeling?.autolabel, labeling?.setId, editing, item?.id]);

  const select = (index: number | null, at: number | null = null) => {
    setSelected(index);
    setPoint(index == null ? null : at);
    if (index !== selected) setPlacing(null);
  };

  /** Begin fixing this image from the labels of the work in progress (or this version's). */
  const startFrom = (detail: ItemDetail) => {
    const rev = detail.revisions.find((r) => r.id === detail.edit.revision_id);
    const begin = labelsToFix(detail);
    setBoxes(begin);
    setBaseline(JSON.stringify(begin));
    setUndo([]);
    setRedo([]);
    setSelected(null);
    setPoint(null);
    setSketch([]);
    setPlacing(null);
    setTheirs(null);
    if (rev) setRevisionId(rev.id);
    setCompareId(null);
  };

  // opened from two versions side by side: the other one's labels come along
  const other = new URLSearchParams(filterQuery).get("versus");
  const against = other ? `?versus=${other}` : "";
  const load = async (itemId: number) => {
    const detail = await api<ItemDetail>(`/releases/${releaseId}/items/${itemId}${against}`);
    setItem(detail);
    return detail;
  };

  useEffect(() => {
    let alive = true;
    setError(null);
    void (async () => {
      try {
        const page = await api<ItemPage>(`/releases/${releaseId}/items?${filterQuery}&offset=${index}&limit=1`);
        if (!alive) return;
        if (page.items.length === 0) return setError("이미지를 찾을 수 없습니다.");
        const detail = await api<ItemDetail>(`/releases/${releaseId}/items/${page.items[0].id}${against}`);
        if (!alive) return;
        setItem(detail);
        setInSet(page.items[0].set ? { state: page.items[0].set.state, note: page.items[0].set.note } : null);
        const found = page.items[0];
        setGroups(
          run?.picks.length && found.qa // (a run's findings have a panel of their own)
            ? []
            : found.qa_by
              ? Object.entries(found.qa_by)
                  .filter(([key]) => !(run && key.startsWith("model:")))
                  .map(([key, qa]) => ({ ...qa, key, check: key.split(":")[1] ?? key, title: qaTitles?.[key] ?? key }))
            : found.qa
              ? [{ ...found.qa, key: qaCheck ?? "check", check: qaCheck ?? "", title: qaTitle ?? "" }]
              : [],
        );
        setFoundOn({ revision: detail.revision_id, boxes: detail.revisions.find((r) => r.id === detail.revision_id)?.boxes ?? [] });
        setLetBe(page.items[0].let_be ?? null);
        setLetBeNote("");
        setFull(detail.image_url ? "loading" : "error");
        setHiddenBoxes(new Set());
        setHoverBox(null);
        setFramesOff(new Set());
        setHoverFrame(null);
        setHoverMissing(null);
        setFocusBox(null);
        setRevisionId(detail.revision_id);
        setCompareId(null);
        setNote(null);
        setZoom(1);
        setPan([0, 0]);
        if (editingRef.current) {
          if (detail.edit.allowed) startFrom(detail);
          else setEditing(false);
        }
      } catch (e) {
        if (alive) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      alive = false;
    };
  }, [releaseId, filterQuery, index, reloads]);

  useEffect(() => {
    setRuns(null);
    if (!item) return;
    let alive = true;
    api<PredictionRun[]>(`/releases/${releaseId}/items/${item.id}/prediction-runs`)
      .then((found) => alive && setRuns(found))
      .catch(() => alive && setRuns([]));
    return () => {
      alive = false;
    };
  }, [releaseId, item?.id]);
  const pickRun = (opId: string, on: boolean) => {
    const next = on ? [...shownRuns.filter((id) => id !== opId), opId].slice(-RUN_STYLES.length) : shownRuns.filter((id) => id !== opId);
    setShownRuns(next);
    remember(`${RUNS_KEY}.${releaseId}`, JSON.stringify(next));
  };
  const pickScore = (score: number) => {
    setMinScore(score);
    remember(SCORE_KEY, String(score));
  };
  // the runs laid over this image, in the order they were picked (that order gives each its letter and dash)
  const overlays = shownRuns
    .map((id) => (runs ?? []).find((r) => r.op_id === id))
    .filter((r): r is PredictionRun => Boolean(r))
    .map((run) => ({ run, style: RUN_STYLES[shownRuns.indexOf(run.op_id)] }));
  const pred = checkOp ? ((runs ?? []).find((r) => r.op_id === checkOp) ?? null) : null;

  // ---- editing steps (each one an undo step)
  const commit = (before: Box[]) => {
    setUndo((u) => [...u.slice(-99), before]);
    setRedo([]);
  };
  const apply = (next: Box[]) => {
    commit(boxes);
    setBoxes(next);
  };
  const undoStep = () => {
    if (!undo.length) return;
    setRedo((r) => [...r, boxes]);
    setBoxes(undo[undo.length - 1]);
    setUndo((u) => u.slice(0, -1));
    select(null);
  };
  const redoStep = () => {
    if (!redo.length) return;
    setUndo((u) => [...u, boxes]);
    setBoxes(redo[redo.length - 1]);
    setRedo((r) => r.slice(0, -1));
    select(null);
  };
  const replace = (index: number, label: Box) => apply(boxes.map((b, i) => (i === index ? label : b)));
  const removeSelected = () => {
    if (selected == null) return;
    apply(boxes.filter((_, i) => i !== selected));
    select(null);
  };
  /** Delete the picked point: an outline corner goes (three stay at least), a keypoint becomes "not labelled". */
  const removePoint = () => {
    if (selected == null || point == null) return;
    const b = boxes[selected];
    if (kind === "outline") {
      const pts = outlineOf(b);
      if (pts.length <= 3) return removeSelected();
      pts.splice(point, 1);
      replace(selected, polygonShape(b[0], pts));
    } else if (kind === "pose") {
      const kps = keypointList(b);
      kps[point] = [0, 0, 0];
      replace(selected, withKeypoints(b, kps));
    }
    setPoint(null);
  };
  const setSeen = (at: number, seen: number) => {
    if (selected == null) return;
    const b = boxes[selected];
    const kps = keypointList(b);
    if (!kps[at] || kps[at][2] === seen) return;
    kps[at] = seen === 0 ? [0, 0, 0] : [kps[at][0], kps[at][1], seen];
    replace(selected, withKeypoints(b, kps));
    setPoint(seen === 0 ? null : at);
  };
  /** A label becomes a place to hide (it keeps in mind what it was thought to be), and a place a label. */
  const hideSelected = () => {
    if (selected == null || isPlace(boxes[selected])) return;
    replace(selected, toPlace(boxes[selected]));
    setPoint(null);
    setPlacing(null);
  };
  const labelPlace = (id: number) => {
    if (selected == null || !isPlace(boxes[selected])) return;
    const box = [id, ...boxes[selected].slice(1, 5)];
    replace(selected, kind === "pose" ? [...box, ...Array.from({ length: keypointNames(id).length * 3 }, () => 0)] : box);
  };
  const pickClass = (id: number) => {
    setDrawClass(id);
    setHiding(false);
    if (task === "classify") {
      if (boxes[0]?.[0] !== id) apply([[id]]);
    } else if (selected != null && boxes[selected] && isPlace(boxes[selected])) {
      labelPlace(id);
    } else if (selected != null && boxes[selected] && boxes[selected][0] !== id) {
      replace(selected, [id, ...boxes[selected].slice(1)]);
    }
  };
  const toBackground = () => {
    if (!labels.length) return;
    apply(places); // what is hidden stays hidden
    select(null);
  };
  const paste = () => {
    const b = clip.current;
    if (!b || !shapes) return;
    apply([...boxes, moveShape(b, task, 0.02, 0.02)]);
    select(boxes.length);
  };
  const closeSketch = () => {
    if (sketch.length < 3) return;
    apply([...boxes, polygonShape(drawClass, sketch)]);
    setSketch([]);
    select(boxes.length);
  };
  const toggleDrawing = (on: boolean, place = false) => {
    setDrawing(on);
    setHiding(on && place);
    setSketch([]);
    setPlacing(null);
    if (on) select(null);
  };

  /** One step on the labels being fixed (fixing starts if it has not). */
  const change = (to: (current: Box[]) => Box[]) => {
    if (!item?.edit.allowed) return;
    if (editing) {
      apply(to(boxes));
      return;
    }
    const begin = labelsToFix(item);
    startFrom(item);
    setBoxes(to(begin));
    setUndo([begin]); // one undo step brings the labels back as they were
    setNote(null);
    setEditing(true);
  };

  /** Take predictions as labels: added to the labels being fixed (fixing starts if it has not). */
  const takePredictions = (labels: Box[]) => {
    if (!item?.edit.allowed || !labels.length) return;
    change((current) => (task === "classify" ? copy(labels.slice(0, 1)) : [...current, ...copy(labels)]));
  };

  /** Take the model's box in place of a label's (박스가 어긋난 라벨): the label keeps its place in the list and its class.
   * A label changed since is left as it is. */
  const takeBoxes = (pairs: BoxPair[]) => {
    if (!item?.edit.allowed || !foundOn.boxes.length) return;
    const swap = (current: Box[]) => {
      const next = copy(current);
      const where = followLabels(foundOn.boxes, current);
      for (const p of pairs) {
        const now = where[p.i];
        if (now?.same) next[now.at] = [next[now.at][0], ...p.b.slice(1)];
      }
      return next;
    };
    change(swap);
  };

  const beginEdit = () => {
    if (!item?.edit.allowed) return;
    startFrom(item);
    setNote(null);
    setEditing(true);
  };
  const stopEdit = () => {
    if (unsaved && !window.confirm("저장하지 않은 고친 내용이 있습니다. 버리고 그만 고칠까요?")) return;
    setEditing(false);
    setTheirs(null);
    toggleDrawing(false);
    select(null);
    setFocusBox(null); // picked by its number before the fixes
    if (item) setRevisionId(item.revision_id);
  };

  /** Save this image's labels into the work in progress. ``force``: over a fix someone made in between.
   * Returns the saved labels' revision, or 0 when nothing was saved. */
  const save = async (force = false): Promise<number> => {
    if (!item) return 0;
    setSaving(true);
    setNote(null);
    const [before, after, outline] = [undo, redo, sketch];
    try {
      const body = { boxes: labels, hidden: placesOf(boxes), parent_revision_id: item.edit.revision_id, force, label_set: labeling?.setId ?? "" };
      const saved = await api<Saved>(`/releases/${releaseId}/items/${item.id}/labels`, { method: "PUT", body });
      if (saved.set) setInSet((s) => ({ note: s?.note ?? "", state: saved.set!.state }));
      if (labeling) void refreshProgress();
      const detail = await load(item.id);
      startFrom(detail);
      setUndo(before); // saved is not the end of it: a step back is still one
      setRedo(after);
      setSketch(outline);
      setRevisionId(saved.revision_id);
      setNote({ kind: "saved", text: `작업 중에 저장했습니다 · 고친 이미지 ${saved.edited.toLocaleString()}장` });
      found.saved({ index, item: item.id, name: item.file_name, release: saved.release_id, from: item.edit.revision_id, to: saved.revision_id });
      onSaved?.();
      return saved.revision_id;
    } catch (e) {
      const text = e instanceof Error ? e.message : String(e);
      const status = e instanceof ApiError ? e.status : -1;
      if (status === 412) return await compareWithTheirs(item, text);
      if (status === 0) setNote({ kind: "away", text: "저장하지 못했습니다. Hub에 연결할 수 없습니다. 그린 것은 이 창에 그대로 있습니다." });
      else setNote({ kind: "error", text });
      return 0;
    } finally {
      setSaving(false);
    }
  };
  /** This image's labels, fixed in this dataset, into its original as well: on purpose, one image at a time. */
  const giveOrigin = async () => {
    if (!item?.edit.own) return;
    try {
      const got = await api<{ images: number; words: string[] }>(`/releases/${releaseId}/origins/give`, { body: { items: [item.id] } });
      setNote(
        got.images > 0
          ? { kind: "saved", text: `${item.edit.own.origin}의 작업 중에 넣었습니다. 거기서 확정하면 원본의 라벨이 됩니다.` }
          : { kind: "error", text: got.words[0] ?? "원본에서도 고치는 중이거나 이미 넣은 라벨이라 넣지 않았습니다." },
      );
    } catch (e) {
      setNote({ kind: "error", text: e instanceof Error ? e.message : String(e) });
    }
  };
  /** More classes, into the work in progress; what is being drawn stays. */
  const addClasses = async (names: string[]) => {
    if (!item) return;
    const made = await postClasses(releaseId, names);
    const detail = await api<ItemDetail>(`/releases/${releaseId}/items/${item.id}`);
    const now = detail.revisions.find((r) => r.id === detail.edit.revision_id);
    const { mine: own, theirs: other } = versus(JSON.parse(baseline) as Box[], together(now?.boxes ?? [], now?.hidden ?? []));
    // someone else's fix since then is not taken for the start of this one: the save finds out and asks
    if (own.length + other.length > 0) detail.edit.revision_id = item.edit.revision_id;
    setItem(detail);
    const id = made.classes.find((c) => c.name === made.added[0])?.id;
    if (id != null) setDrawClass(id);
    setNote({ kind: "saved", text: `작업 중에 클래스를 더했습니다: ${made.added.join(", ")}` });
    onSaved?.();
  };
  /** The save was refused, for someone else saved first: their labels are laid over one's own, which stay as they
   * are. When both say the same (or it was this very save, whose answer was lost) there is nothing to choose. */
  const compareWithTheirs = async (mine: ItemDetail, why: string): Promise<number> => {
    try {
      const detail = await api<ItemDetail>(`/releases/${releaseId}/items/${mine.id}`);
      const rev = detail.revisions.find((r) => r.id === detail.edit.revision_id);
      const found = together(copy(rev?.boxes ?? []), rev?.hidden ?? []);
      const [kind, who] = (rev?.source ?? "").split(":");
      const { mine: own, theirs: other } = versus(boxes, found);
      if (own.length + other.length === 0) return await save(true);
      setTheirs({ item: detail, boxes: found, who: kind === "human" && who ? who : "다른 사람" });
      select(null);
    } catch (e) {
      setNote({ kind: "error", text: `${why} ${e instanceof Error ? e.message : ""}`.trim() });
    }
    return 0;
  };
  /** Theirs in place of one's own; one step of undo brings one's own back. */
  const takeTheirs = () => {
    if (!theirs) return;
    setItem(theirs.item);
    startFrom(theirs.item);
    setUndo([...undo, boxes]);
    setNote({ kind: "saved", text: `${theirs.who}의 라벨로 바꿨습니다. 되돌리기를 누르면 내 라벨이 돌아옵니다.` });
  };
  // a save that found no Hub: say when it is worth another try
  useEffect(
    () =>
      hub.back(() =>
        setNote((n) => (n?.kind === "away" ? { kind: "away", text: "Hub에 다시 연결됐습니다. 그린 것은 아직 저장되지 않았습니다." } : n)),
      ),
    [],
  );
  const revertImage = async () => {
    if (!item?.edit.draft_id) return;
    if (!window.confirm("이 이미지의 라벨을 작업 중의 바탕 버전 라벨로 되돌릴까요?")) return;
    try {
      await api(`/releases/${item.edit.draft_id}/items/${item.id}/revert`, { method: "POST" });
      const detail = await load(item.id);
      if (editing) startFrom(detail);
      else setRevisionId(detail.revision_id);
      setNote({ kind: "saved", text: "바탕 버전의 라벨로 되돌렸습니다." });
      onSaved?.();
    } catch (e) {
      setNote({ kind: "error", text: e instanceof Error ? e.message : String(e) });
    }
  };

  /** Labeling: this image is done (saved if changed; looked at and left as it is otherwise), on to the next. */
  const finishAndNext = async () => {
    if (!labeling || !item) return;
    const startedAs = item.revisions.find((r) => r.id === item.edit.revision_id)?.state;
    if (dirty || (editing && (startedAs === "unlabelled" || unseen.length > 0))) {
      // nothing drawn on an image nobody had labelled: it is background now (looked at, nothing to find)
      if (!(await save())) return;
    } else if (inSet?.state !== "approved") {
      try {
        const done = await api<{ state: SetState }>(`/label-sets/${labeling.setId}/items/${item.id}/done`, { method: "POST" });
        setInSet((s) => ({ note: s?.note ?? "", state: done.state }));
        void refreshProgress();
        onSaved?.();
      } catch (e) {
        setNote({ kind: "error", text: e instanceof Error ? e.message : String(e) });
        return;
      }
    }
    if (index < total - 1) setIndex(index + 1);
    else setEnded(index);
  };
  /** Review: approve this image (with the fix just made, if any), or send it back with a reason. */
  const reviewItem = async (approve: boolean) => {
    if (!labeling || !item) return;
    let reason = "";
    if (!approve) {
      reason = askReason();
      if (!reason) return;
    }
    if (dirty && !(await save())) return;
    try {
      const done = await api<{ state: SetState; note: string }>(`/label-sets/${labeling.setId}/items/${item.id}/review`, {
        body: { approve, note: reason },
      });
      setInSet({ state: done.state, note: done.note });
      void refreshProgress();
      onSaved?.();
    } catch (e) {
      setNote({ kind: "error", text: e instanceof Error ? e.message : String(e) });
      return;
    }
    if (index < total - 1) setIndex(index + 1);
    else setEnded(index);
  };

  // ---- 검수 by an 오토라벨 run: what it found here, followed through the labels being fixed
  const found = useRunFound({
    basis: run,
    releaseId,
    item,
    index,
    reloads,
    fixing: editing ? boxes : null,
    undone: editing ? undo.length : 0,
    change,
    undoStep,
    addClasses,
    onSaved,
    goBack: (to) => {
      setReloads((n) => n + 1);
      setIndex(to);
    },
    onError: (text) => setNote(text ? { kind: "error", text } : null),
  });

  // The work in progress itself is listed and this image was fixed since it was opened, or a run's findings on it were
  // settled by a word: it may have left the list.
  const mayHaveLeft = Boolean(item && ((item.edit.draft_id === releaseId && item.revision_id !== foundOn.revision) || found.said));
  const go = async (to: number) => {
    const changed = mayHaveLeft || (dirty && item?.edit.draft_id === releaseId);
    if (to < 0 || to === index || (to >= total && !changed)) return;
    if (editing && sketch.length > 0 && !window.confirm("그리던 윤곽을 닫지 않았습니다. 버리고 넘어갈까요?")) return;
    if (dirty && !(await save())) return;
    if (to > index && changed) {
      try {
        const page = await api<ItemPage>(`/releases/${releaseId}/items?${filterQuery}&offset=${index}&limit=1`);
        if (page.items[0]?.id !== item?.id) {
          // it did: the next one is at its place now
          if (page.items.length) setReloads((n) => n + 1);
          else setNote({ kind: "saved", text: "목록의 마지막 이미지입니다." });
          return;
        }
      } catch (e) {
        setNote({ kind: "error", text: e instanceof Error ? e.message : String(e) });
        return;
      }
      if (to >= total) return;
    }
    setIndex(to);
  };
  const close = (): boolean => {
    if (unsaved && !window.confirm(UNSAVED)) return false;
    onClose();
    return true;
  };
  /** A link to the very screen behind this view: it only closes. Any other link asks and leads on by itself. */
  const closeIfHere = (e: React.MouseEvent<HTMLAnchorElement>) => {
    if (e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.currentTarget.hash !== window.location.hash) return;
    e.preventDefault();
    close();
  };

  // ---- zoom and pan
  const w = item?.width ?? 1;
  const h = item?.height ?? 1;
  const revision = item?.revisions.find((r) => r.id === revisionId) ?? null;
  const compare = editing ? null : (item?.revisions.find((r) => r.id === compareId && r.id !== revisionId) ?? null);
  // Fit the image (or two of them, side by side) inside the stage whatever its aspect ratio.
  const pair = Boolean(compare);
  const room = pair ? (stage.w - 12) / 2 : stage.w;
  const fitWidth = Math.max(0, Math.min(room, ((stage.h - (pair ? 26 : 0)) * w) / h));
  const fitHeight = (fitWidth * h) / w;
  const frameStyle = { width: fitWidth, height: fitHeight };

  /** Keep the zoomed image covering its frame. */
  const clampPan = ([x, y]: Pt, z: number): Pt => [
    Math.min(0, Math.max(fitWidth - fitWidth * z, x)),
    Math.min(0, Math.max(fitHeight - fitHeight * z, y)),
  ];
  /** Zoom by ``factor`` keeping the image point under (cx, cy) where it is. */
  const zoomAt = (factor: number, cx?: number, cy?: number, frame?: Element | null) => {
    const { zoom, pan } = view.current;
    const next = Math.min(MAX_ZOOM, Math.max(1, zoom * factor));
    if (next === zoom) return;
    if (next === 1) {
      setZoom(1);
      setPan([0, 0]);
      return;
    }
    const rect = (frame ?? stageRef.current?.querySelector(".viewer-frame"))?.getBoundingClientRect();
    if (!rect) return;
    const x = (cx ?? rect.left + rect.width / 2) - rect.left;
    const y = (cy ?? rect.top + rect.height / 2) - rect.top;
    const lx = (x - pan[0]) / zoom; // the point under the pointer, in unzoomed frame pixels
    const ly = (y - pan[1]) / zoom;
    setZoom(next);
    setPan(clampPan([x - lx * next, y - ly * next], next));
  };
  const fit = () => {
    setZoom(1);
    setPan([0, 0]);
  };
  const wheelRef = useRef<(e: WheelEvent) => void>(() => {});
  wheelRef.current = (e: WheelEvent) => {
    if (!item) return;
    e.preventDefault();
    const frame = (e.target as Element).closest?.(".viewer-frame");
    zoomAt(Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015)), e.clientX, e.clientY, frame);
  };
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => wheelRef.current(e);
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);
  /** A drag moves the zoomed image: any drag while only looking, space + drag or the middle button while fixing. */
  const ownBox = useRef(new Map<string, number[]>()); // labels that took a model's box here: what each was
  const pressed = useRef<Pt | null>(null); // where a press began, to tell it from a drag
  const panDown = (e: React.PointerEvent) => {
    if (e.button === 0) pressed.current = [e.clientX, e.clientY];
    if (zoom <= 1) return;
    if (!(e.button === 1 || space || (!editing && e.button === 0))) return;
    e.preventDefault();
    panning.current = { x: e.clientX, y: e.clientY, from: pan };
    setGrabbing(true);
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
  };
  /** Where on the picture the pointer is (shares of it), and how much a few screen pixels are there. */
  const pointOn = (e: React.MouseEvent): { at: Pt; near: Pt } | null => {
    const box = stageRef.current?.querySelector(".viewer-canvas")?.getBoundingClientRect();
    if (!box?.width || e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) return null;
    return { at: [(e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height], near: [4 / box.width, 4 / box.height] };
  };
  const panMove = (e: React.PointerEvent) => {
    const start = panning.current;
    if (!start && run && !drawing && e.buttons === 0) found.point(pointOn(e), editing);
    if (!start) return;
    setPan(clampPan([start.from[0] + e.clientX - start.x, start.from[1] + e.clientY - start.y], zoom));
  };
  const panUp = (e?: React.PointerEvent) => {
    const from = pressed.current;
    pressed.current = null;
    panning.current = null;
    setGrabbing(false);
    if (!e || e.type !== "pointerup" || !from || drawing || space || placing != null) return;
    if (Math.hypot(e.clientX - from[0], e.clientY - from[1]) > 4) return;
    const p = pointOn(e);
    if (run && found.press(p, editing)) return;
    if (!p || editing || compare || !shapes || !shownRevision) return;
    // only looking: the smallest label there is picked, as a press on its row does
    const at = shownRevision.boxes
      .map((b, i) => ({ b, i }))
      .filter(({ b, i }) => b.length >= 5 && !boxOff(shownRevision, i) && shownBox(shownRevision, b))
      .filter(({ b }) => Math.abs(p.at[0] - b[1]) <= b[3] / 2 + p.near[0] && Math.abs(p.at[1] - b[2]) <= b[4] / 2 + p.near[1])
      .sort((a, b) => a.b[3] * a.b[4] - b.b[3] * b.b[4])[0]?.i;
    setFocusBox(at == null || at === focusBox ? null : at);
  };

  // One listener; it always calls the newest handler (the editor's state changes on every step).
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {});
  keyRef.current = (e: KeyboardEvent) => {
    const key = keyOf(e); // by the place on the keyboard when Korean is on
    if (typingIn(e.target) || heldBy(e.target, key)) return;
    const mod = e.ctrlKey || e.metaKey;
    if (key === "Enter" && ended === index) return; // it presses what comes after the part's last image
    if (key === " ") {
      e.preventDefault();
      setSpace(true);
      return;
    }
    if (!mod && (key === "0" || key === "+" || key === "=" || key === "-")) {
      if (key === "0") fit();
      else zoomAt(key === "-" ? 1 / 1.4 : 1.4);
      return;
    }
    if (editing) {
      if (mod && key === "s") {
        e.preventDefault();
        void save();
        return;
      }
      if (mod && (key === "z" || key === "y")) {
        e.preventDefault();
        if (key === "y" || e.shiftKey) redoStep();
        else undoStep();
        return;
      }
      if (mod && key === "c") {
        if (selected != null) clip.current = boxes[selected];
        return;
      }
      if (mod && key === "v") {
        e.preventDefault();
        paste();
        return;
      }
      if (key === "Enter" && sketch.length) {
        e.preventDefault();
        closeSketch();
        return;
      }
      if (key === "Enter" && labeling?.mode === "label") {
        e.preventDefault();
        void finishAndNext();
        return;
      }
      if (key === "Delete" || key === "Backspace") {
        e.preventDefault();
        if (sketch.length) setSketch(sketch.slice(0, -1));
        else if (point != null) removePoint();
        else removeSelected();
        return;
      }
      if (key === "b" && shapes) {
        toggleDrawing(!drawing || hiding);
        return;
      }
      if (key === "h" && shapes) {
        // the picked label is hidden; with none picked, the next box drawn is a place to hide
        if (selected != null && !isPlace(boxes[selected])) hideSelected();
        else toggleDrawing(!(drawing && hiding), true);
        return;
      }
      if (key === "v") {
        toggleDrawing(false);
        return;
      }
      if (/^[1-9]$/.test(key)) {
        const c = classes[Number(key) - 1];
        if (c) pickClass(c.id);
        return;
      }
      if (key === "Escape") {
        e.preventDefault();
        if (sketch.length) setSketch([]);
        else if (placing != null) setPlacing(null);
        else if (drawing) toggleDrawing(false);
        else if (point != null) setPoint(null);
        else if (selected != null) select(null);
        else stopEdit();
        return;
      }
    }
    if (mod) return;
    if (key === "m") {
      toggleBox(hoverBox ?? pickedLabel);
      return;
    }
    if (run && !labeling && (key === "a" || key === "x" || key === "z")) {
      if (key === "z") void found.back();
      else if (key === "x" && found.hot) found.out(found.hot);
      else found.all(key === "a" ? "in" : "out");
      return;
    }
    if (labeling?.mode === "review" && (key === "a" || key === "r")) {
      void reviewItem(key === "a");
      return;
    }
    if (labeling?.mode === "label" && key === "Enter") {
      void finishAndNext();
      return;
    }
    if (key === "Escape") close();
    else if (key === "ArrowRight") void go(index + 1);
    else if (key === "ArrowLeft") void go(index - 1);
    else if (key === "e" && !editing) beginEdit();
    else if (key === "l") setShowLabels((v) => !v);
    else if (key === "n") setShowNames((v) => !v);
    else if (key === "f") setFill((v) => !v);
    else if (key === "p") setShowPred((v) => !v);
    else if (key === "h") setShowPlaces((v) => !v);
    else if (key === "q") setShowFlagged((v) => !v);
    else if (key === "d") setShowDiff((v) => !v);
    else if (key === "o" && allDone) void nextFixed();
    else if (key === "o" && theOne) void judge(theOne);
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => keyRef.current(e);
    const onKeyUp = (e: KeyboardEvent) => keyOf(e) === " " && setSpace(false);
    const onBlur = () => setSpace(false);
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);
  const currentRev = item?.revisions.find((r) => r.id === item.revision_id)?.rev ?? null;
  // A label revision goes by the versions that carry it; the bare revision number means nothing to people.
  const versionsOf = (rev: number) => {
    const here = item?.releases.find((r) => r.current)?.dataset;
    return (item?.releases ?? []).filter((r) => r.rev === rev).map((r) => (r.dataset === here ? r.version : `${r.dataset} ${r.version}`));
  };
  const revisionName = (r: Revision) => versionsOf(r.rev).join(" · ") || "버전에 없는 라벨";
  const inDraft = Boolean(item && item.edit.draft_id === releaseId);

  // Labels of another label space are matched to this version's classes by name (colour, "only these classes").
  const here = useMemo(() => new Map(classes.map((c) => [c.name, c.id])), [classes]);
  const foreign = (r: Revision | null) => Boolean(r && item && r.label_space.id !== item.release_label_space_id);
  const namesOf = (r: Revision) => Object.fromEntries(r.classes.map((c) => [c.id, c.name])) as Record<number, string>;
  const colorIn = (r: Revision, cls: number) => {
    if (isPlace([cls])) return PLACE_COLOR;
    if (!foreign(r)) return colorOf(cls);
    const same = here.get(namesOf(r)[cls]);
    return same != null ? colorOf(same) : classColor(cls);
  };
  const shownBox = (r: Revision, b: number[]) => {
    const name = isPlace(b) ? PLACE_NAME : (namesOf(r)[b[0]] ?? String(b[0]));
    if (isPlace(b)) return !hidden.has(name);
    return !hidden.has(name) && !(onlyHere && foreign(r) && classes.length > 0 && !here.has(name));
  };
  const visible = (r: Revision) => r.boxes.filter((b) => shownBox(r, b));
  const boxOff = (r: Revision, i: number) => hiddenBoxes.has(`${r.id}:${i}`);

  // While fixing, the labels being fixed are drawn like a revision of this version's classes.
  const editRevision: Revision | null =
    editing && revision
      ? { ...revision, id: -1, boxes, box_count: boxes.length, classes, label_space: { ...revision.label_space, id: item?.release_label_space_id ?? "" } }
      : null;
  const shownRevision = editRevision ?? revision;

  const counts = useMemo(() => {
    const map = new Map<string, { n: number; id: number }>();
    if (!shownRevision) return [];
    const names = Object.fromEntries(shownRevision.classes.map((c) => [c.id, c.name])) as Record<number, string>;
    for (const box of shownRevision.boxes) {
      const name = isPlace(box) ? PLACE_NAME : (names[box[0]] ?? String(box[0]));
      map.set(name, { n: (map.get(name)?.n ?? 0) + 1, id: box[0] });
    }
    return [...map.entries()].sort((a, b) => b[1].n - a[1].n);
  }, [shownRevision]);

  const toggleClass = (name: string) => {
    const next = new Set(hidden);
    if (next.has(name)) next.delete(name);
    else next.add(name);
    setHidden(next);
  };

  const font = Math.max(w, h) / 70 / zoom; // names stay the same size on screen when zoomed in
  // So do the lines: a screen pixel in the image's own. (``vector-effect: non-scaling-stroke`` does not know of the
  // zoom, a CSS transform around the drawing: at 8 times, a line of 3 pixels was 24 wide and hid small objects.)
  const px = fitWidth > 0 ? w / (fitWidth * zoom) : 0;
  const dashes = (pattern: string) => pattern.split(" ").map((v) => Number(v) * px).join(" ");

  const drawBoxes = (r: Revision) => {
    const names = namesOf(r);
    // the label pointed at (or picked) in the list stands out; the others step back
    const active = r.id === shownRevision?.id ? (hoverBox ?? focusBox) : null;
    return (
      <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
        {r.boxes.map((b, i) => {
          if (!shownBox(r, b) || boxOff(r, i) || isPlace(b)) return null; // places: hatched, under the labels
          // A classification label has no geometry: it is drawn as a frame around the whole image.
          const [cls, cx = 0.5, cy = 0.5, bw = 1, bh = 1] = b;
          const x = (cx - bw / 2) * w;
          const y = (cy - bh / 2) * h;
          const color = colorIn(r, cls);
          const label = names[cls] ?? String(cls);
          // A segmentation label carries its outline after the box (x1, y1, x2, y2, …);
          // a keypoint label its points (x, y, visibility, …) and the class names them and their limbs.
          const pose = task === "pose";
          const keypoints = pose ? keypointsOf(b) : [];
          const kindOf = r.classes.find((c) => c.id === cls);
          const outline = pose ? [] : b.slice(5);
          const points = outline.map((v, n) => (n % 2 === 0 ? v * w : v * h)).join(" ");
          const thin = outline.length >= 6 || keypoints.length > 0;
          // dots sized to the person, so a crowd of small people stays readable
          const dot = Math.min(font * 0.32, Math.max(font * 0.12, (Math.min(bw * w, bh * h) * 0.045) / zoom));
          const lit = active === i;
          return (
            <g key={i} opacity={active != null && !lit ? 0.35 : 1} className={lit ? "label-lit" : undefined}>
              {lit && (
                <rect
                  x={x}
                  y={y}
                  width={bw * w}
                  height={bh * h}
                  fill="none"
                  stroke="#fff"
                  strokeWidth={5 * px}
                />
              )}
              {outline.length >= 6 && (
                <polygon
                  points={points}
                  fill={color}
                  fillOpacity={fill ? 0.4 : 0.18}
                  stroke={color}
                  strokeWidth={2 * px}
                />
              )}
              <rect
                x={x}
                y={y}
                width={bw * w}
                height={bh * h}
                strokeDasharray={thin && !lit ? dashes("4 3") : undefined}
                fill={(fill || lit) && !thin ? color : "none"}
                fillOpacity={lit ? 0.18 : 0.25}
                stroke={color}
                strokeWidth={(lit ? 3 : 2) * px}
              />
              {(kindOf?.skeleton ?? []).map(([a, c], n) =>
                keypoints[a] && keypoints[c] && keypoints[a][2] > 0 && keypoints[c][2] > 0 ? (
                  <line
                    key={`l${n}`}
                    x1={keypoints[a][0] * w}
                    y1={keypoints[a][1] * h}
                    x2={keypoints[c][0] * w}
                    y2={keypoints[c][1] * h}
                    stroke={color}
                    strokeWidth={2.5 * px}
                  />
                ) : null,
              )}
              {keypoints.map(([kx, ky, seen], n) =>
                seen > 0 ? (
                  <circle
                    key={`p${n}`}
                    cx={kx * w}
                    cy={ky * h}
                    r={dot}
                    fill={seen === 2 ? color : "#0008"}
                    stroke={seen === 2 ? "#fff" : color}
                    strokeWidth={1.5 * px}
                  >
                    <title>{`${kindOf?.keypoints?.[n] ?? n + 1}${seen === 1 ? " (가려짐)" : ""}`}</title>
                  </circle>
                ) : null,
              )}
              {showNames && (
                <>
                  <rect x={x} y={Math.max(0, y - font * 1.35)} width={label.length * font * 0.62 + font * 0.6} height={font * 1.35} fill={color} />
                  <text x={x + font * 0.3} y={Math.max(font, y - font * 0.35)} fontSize={font} fill="#fff" fontWeight="600">
                    {label}
                  </text>
                </>
              )}
            </g>
          );
        })}
      </svg>
    );
  };

  /** Places to hide, hatched under the labels: the revision's, or the ones being fixed. */
  const drawPlaces = (r: Revision) => {
    const at = editing ? boxes.map((b, i) => ({ b, i })).filter(({ b, i }) => isPlace(b) && shownBox(r, b) && !boxOff(r, i)) : [];
    const shownPlaces = editing ? at.map(({ b }) => b) : (r.hidden ?? []);
    const lit = editing && hoverBox != null ? at.findIndex(({ i }) => i === hoverBox) : null;
    return (
      <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" className="places">
        <Places places={shownPlaces} width={w} height={h} line={font * 0.12} lit={lit} />
      </svg>
    );
  };

  /** Classification: the image's class as a badge over it (a frame with a name is lost on a small image). */
  const classBadge = (r: Revision) => {
    const names = namesOf(r);
    const labels = visible(r);
    if (!labels.length) return <span className="class-badge empty">{r.state === "unlabelled" ? "아직 안 함" : "클래스 없음"}</span>;
    return labels.map((b, i) => (
      <span key={i} className="class-badge" style={{ background: colorIn(r, b[0]) }}>
        {names[b[0]] ?? b[0]}
      </span>
    ));
  };

  /** "문제 없음": what the check flagged on this image is right (or, listing those, count it again). The image
   * leaves the list it was in: the same place shows the next one. While fixing too: what was fixed is saved first,
   * and the judgement is of the labels as they are now, in the work in progress as well. */
  const judge = async (check: string | undefined = qaCheck) => {
    if (!item || !check || judging || saving || (!qaLetBe && allSolved)) return;
    if (editing && sketch.length > 0 && !window.confirm("그리던 윤곽을 닫지 않았습니다. 버리고 넘어갈까요?")) return;
    setJudging(true);
    try {
      let looked = item.edit.allowed ? item.edit.revision_id : null;
      if (dirty && !(looked = await save())) return; // it says why, and the fixes stay on the screen
      const path = `/releases/${releaseId}/items/${item.id}/let-be`;
      if (qaLetBe) await api(`${path}?check=${encodeURIComponent(check)}${looked ? `&revision_id=${looked}` : ""}`, { method: "DELETE" });
      else await api(path, { method: "PUT", body: { check, note: letBeNote, revision_id: looked } });
      onSaved?.();
      if (groups.length > 1 || (run && !qaCheck)) {
        // several checks: the image stays while another of them still finds something here
        setReloads((n) => n + 1);
        return;
      }
      if (total <= 1) onClose(); // (nothing is unsaved here)
      else if (index >= total - 1) setIndex(index - 1);
      else setReloads((n) => n + 1);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setJudging(false);
    }
  };
  const letBeWord = dirty ? "저장하고 문제 없음" : "문제 없음";
  /** Everything the check found here is fixed: save it and show the next one, in the same place and by the same key as
   * "문제 없음". In the work in progress the image leaves the list by itself; one a check still points at (the model
   * draws it otherwise all the same) was just looked at and fixed by hand: kept as right, so it does not come again. */
  const nextFixed = async () => {
    if (!item || judging || saving) return;
    if (editing && sketch.length > 0 && !window.confirm("그리던 윤곽을 닫지 않았습니다. 버리고 넘어갈까요?")) return;
    setJudging(true);
    try {
      let looked = item.edit.allowed ? item.edit.revision_id : null;
      if (dirty && !(looked = await save())) return; // it says why, and the fixes stay on the screen
      if (inDraft) {
        const page = await api<ItemPage>(`/releases/${releaseId}/items?${filterQuery}&offset=${index}&limit=1`);
        const there = page.items[0];
        if (there?.id === item.id) {
          const left = qaCheck ? [qaCheck] : Object.keys(there.qa_by ?? {}).map((key) => key.split(":")[1] ?? key);
          for (const check of left)
            await api(`/releases/${releaseId}/items/${item.id}/let-be`, { method: "PUT", body: { check, note: "", revision_id: looked } });
          onSaved?.();
        }
        if (total <= 1) onClose(); // (nothing is unsaved here)
        else if (index >= total - 1) setIndex(index - 1);
        else setReloads((n) => n + 1);
      } else if (index >= total - 1) setNote({ kind: "saved", text: "목록의 마지막 이미지입니다." });
      else setIndex(index + 1);
    } catch (e) {
      setNote({ kind: "error", text: e instanceof Error ? e.message : String(e) });
    } finally {
      setJudging(false);
    }
  };
  const className = (id: number) => (classes.find((c) => c.id === id) ?? item?.versus?.gone_classes.find((c) => c.id === id))?.name ?? String(id);
  // What the checks found, numbered across the image in the panel's order (the model's boxes first in a group). Each
  // is judged again on the labels as they are now (being fixed, or saved in the work in progress), so what was
  // deleted or changed is no longer pointed at, and no other label takes its number.
  const fixedRev = item?.edit.allowed ? (item.revisions.find((r) => r.id === item.edit.revision_id) ?? null) : null;
  const nowLabels = useMemo(() => {
    if (editing) return boxes;
    if (!fixedRev || fixedRev.id === foundOn.revision) return foundOn.boxes;
    if (!foreign(fixedRev)) return fixedRev.boxes;
    const names = namesOf(fixedRev); // the work in progress has other classes: matched by name
    return fixedRev.boxes.map((b) => [here.get(names[b[0]]) ?? -1, ...b.slice(1)]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editing, boxes, fixedRev, foundOn, here]);
  const followed = useMemo(() => followLabels(foundOn.boxes, nowLabels), [foundOn, nowLabels]);
  /** Where a flagged label is among the labels shown (-1: not there). */
  const shownAt = (i: number): number => {
    if (!editing && revision?.id === foundOn.revision) return i;
    return editing || (fixedRev && revision?.id === fixedRev.id) ? (followed[i]?.at ?? -1) : -1;
  };
  const numbered = (() => {
    let n = run ? found.panel.rows.length : 0; // (the run's own findings come first)
    return groups.map((group) => {
      const stateOf = (i: number) => foundState(group.check, group.limit, followed[i], nowLabels, w, h);
      if (group.ious) {
        // a label and the model's box of the same object: one number for both
        const pairs: BoxPair[] = group.boxes.map((i, j) => ({
          key: `${group.key}:b:${i}`,
          i,
          // (several models' box is a box only: a pose keeps the keypoints the label has)
          b: group.level ? [...(group.predicted?.[j] ?? []), ...(foundOn.boxes[i]?.slice(5) ?? [])] : (group.predicted?.[j] ?? []),
          fit: fitFound(group, j),
          score: group.scores?.[j] ?? 0,
          iou: group.ious?.[j] ?? 0,
          inside: group.inside?.[j] ?? 0,
          covers: group.covers?.[j] ?? false,
          open: stateOf(i) === "open",
          n: ++n,
        }));
        return { group, pairs, predicted: [], labels: [], solved: pairs.filter((p) => !p.open).length, left: pairs.filter((p) => p.open).length };
      }
      const predicted = (group.predicted ?? []).map((b, j) => ({
        key: `${group.key}:p:${j}`,
        b,
        score: group.scores?.[j] ?? 0,
        open: !nowLabelled(b, nowLabels, followed),
        n: ++n,
      }));
      const labels = group.boxes.map((i) => ({ key: `${group.key}:l:${i}`, i, open: stateOf(i) === "open", n: ++n }));
      const all = [...predicted, ...labels];
      const left = all.filter((f) => f.open).length;
      return {
        group,
        pairs: [] as BoxPair[],
        predicted: predicted.filter((p) => p.open),
        labels: labels.filter((l) => l.open),
        solved: all.length - left,
        left,
      };
    });
  })();
  const anyPairs = numbered.some((g) => g.pairs.some((p) => p.open));
  const anyFound = numbered.some((g) => g.left > 0);
  const allSolved = !anyFound && numbered.some((g) => g.solved > 0);
  /** The check 문제 없음 (O) is about: the one picked, or of several the only one that still finds something here. */
  const openGroups = numbered.filter((g) => g.left > 0);
  const theOne = qaCheck ?? (qaTitles && !run && openGroups.length === 1 ? openGroups[0].group.check : undefined);
  /** Nothing the checks found is left (or a model's check finds nothing on the labels as they are by now): O goes on. */
  const foundNothing = groups.length === 0 && (MODEL_CHECKS as readonly string[]).includes(qaCheck ?? "");
  const allDone = !run && !qaLetBe && (allSolved || foundNothing);
  /** What the checks found: a thick yellow frame around each with its number and class over it (where the
   * labels shown have it); the panel lists the same numbers. */
  const drawChecks = (labels: number[][] | null) =>
    drawFrames(
      numbered.flatMap(({ predicted, labels: ls, pairs }) => [
        ...pairs
          .filter((p) => p.open && !framesOff.has(p.key))
          .flatMap((p) => {
            const b = labels?.[shownAt(p.i)];
            return [
              ...(b && b.length >= 5 ? [{ key: p.key, box: b, tag: `${p.n} 라벨` }] : []),
              { key: p.key, box: p.b, tag: `${p.n} 모델 ${Math.round(p.score * 100)}%`, model: true },
            ];
          }),
        ...predicted
          .filter((p) => p.b.length >= 5 && !framesOff.has(p.key))
          .map((p) => ({ key: p.key, box: p.b, tag: `${p.n} ${className(p.b[0])} ${Math.round(p.score * 100)}%` })),
        ...(labels
          ? ls.flatMap((l) => {
              const b = labels[shownAt(l.i)];
              return b && b.length >= 5 && !framesOff.has(l.key) ? [{ key: l.key, box: b, tag: `${l.n} ${className(b[0])}` }] : [];
            })
          : []),
      ]),
      hoverFrame,
    );
  /** A row's eye: its frame off or on. */
  const frameEye = (key: string, n: number) => {
    const off = framesOff.has(key);
    return (
      <button
        className="icon-btn label-eye"
        onClick={(e) => {
          e.stopPropagation(); // the eye turns the frame off; it picks nothing
          setFramesOff((was) => {
            const next = new Set(was);
            if (next.has(key)) next.delete(key);
            else next.add(key);
            return next;
          });
        }}
        aria-pressed={!off}
        title={off ? "이 테두리 보이기" : "이 테두리만 끄기"}
        aria-label={`검수 ${n} ${off ? "보이기" : "끄기"}`}
      >
        <Icon name={off ? "eye-off" : "eye"} size={15} />
      </button>
    );
  };
  /** Yellow frames, each with its tag ([class, cx, cy, w, h] boxes); the one ``lit`` stands out. They go round the
   * outside of the label's own line, so a small object stays in sight. */
  const drawFrames = (frames: { key: string; box: number[]; tag: string; model?: boolean }[], litKey: string | null) => {
    // Flagged labels often lie on each other (that is what some checks find): their tags go side by side.
    const placed: { x: number; y: number; width: number }[] = [];
    const tall = font * 1.25;
    return (
    <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" className="flagged">
      {frames.map(({ key: i, box: b, tag: text, model }) => {
        const lit = litKey === i;
        const ink = model ? "#35d6ff" : "#ffd400"; // beside a label, the model's box of the same object: dashed blue
        const box = { x: (b[1] - b[3] / 2) * w, y: (b[2] - b[4] / 2) * h, width: b[3] * w, height: b[4] * h };
        // outside the label's line, but not off the image
        const out = 2.5 * px;
        const x1 = Math.max(px, box.x - out);
        const y1 = Math.max(px, box.y - out);
        const frame = {
          x: x1,
          y: y1,
          width: Math.max(0, Math.min(w - px, box.x + box.width + out) - x1),
          height: Math.max(0, Math.min(h - px, box.y + box.height + out) - y1),
        };
        const width = text.length * font * 0.6 + font * 0.7;
        // under the box (the label's own name is on its top edge); inside it at the image's bottom edge
        const under = frame.y + frame.height;
        let top = under + tall <= h ? under : under - tall;
        let left = Math.min(Math.max(0, box.x), Math.max(0, w - width));
        const row = (top + tall * 3 <= h ? 1 : -1) * (tall + font * 0.1); // more rows go down, or up near the bottom
        const hits = () => placed.find((p) => Math.abs(p.y - top) < tall && left < p.x + p.width && p.x < left + width);
        for (let hit = hits(), tries = 0; hit && tries < 40; hit = hits(), tries++) {
          left = hit.x + hit.width + font * 0.2;
          if (left + width > w) {
            left = Math.min(Math.max(0, box.x), Math.max(0, w - width));
            top += row; // no room to the right: another row
          }
        }
        placed.push({ x: left, y: top, width });
        // the one pointed at in the list stands out, the others step back
        return (
          <g key={model ? `${i}:model` : i} opacity={litKey != null && !lit ? 0.3 : 1}>
            <rect {...frame} fill="none" stroke="rgb(0 0 0 / 0.55)" strokeWidth={(lit ? 4.5 : 3) * px} />
            <rect {...frame} fill="none" stroke={ink} strokeWidth={(lit ? 3 : 1.75) * px} strokeDasharray={model ? dashes("7 4") : undefined} />
            <rect x={left} y={top} width={width} height={tall} fill={ink} stroke="rgb(0 0 0 / 0.6)" strokeWidth={px} />
            <text x={left + font * 0.35} y={top + font * 0.95} fontSize={font * 0.85} fill="#111" fontWeight="700">
              {text}
            </text>
          </g>
        );
      })}
    </svg>
    );
  };
  /** A tag goes under its box; at the image's bottom edge, inside the box instead. */
  const tagTop = (bottom: number) => (bottom + font * 1.2 <= h ? bottom : bottom - font * 1.2);
  // What changed against the base version: the labels shown (or being fixed) next to the base's.
  const baseFound = item?.versus
    ? { ...item.versus, id: item.versus.revision_id, label_space: { id: revision?.label_space.id ?? "" } }
    : item?.edit.base_revision_id != null ? item.revisions.find((r) => r.id === item.edit.base_revision_id) : undefined;
  // An image the base version had no labels for (labelling it from scratch): every label would read "추가".
  const baseRevision = baseFound && (item?.versus || baseFound.boxes.length > 0) ? baseFound : undefined;
  const afterLabels = editing ? labels : revision && revision.id !== baseRevision?.id ? revision.boxes : null;
  const changes =
    baseRevision && afterLabels && (editing || revision?.label_space.id === baseRevision.label_space.id)
      ? diffLabels(baseRevision.boxes, afterLabels)
      : null;
  const changeCount = changes ? changes.added.length + changes.removed.length + changes.moved.length + changes.reclassed.length : 0;
  const hiddenNow = editing ? placesOf(boxes) : (revision?.hidden ?? []);
  const placesChanged =
    baseFound && (editing || (revision && revision.id !== baseFound.id && revision.label_space.id === baseFound.label_space.id))
      ? placeChanges(baseFound.hidden ?? [], hiddenNow)
      : { added: 0, removed: 0 };
  const placesMoved = placesChanged.added + placesChanged.removed > 0;
  /** Added in green, removed as red dashes, moved with its old place dashed, reclassed in orange with old → new. */
  const drawChanges = (before: number[][], after: number[][]) => {
    if (!changes) return null;
    const rect = (b: number[]) => ({ x: (b[1] - b[3] / 2) * w, y: (b[2] - b[4] / 2) * h, width: b[3] * w, height: b[4] * h });
    const tag = (b: number[], text: string, color: string, key: string) => {
      const r = rect(b);
      const width = text.length * font * 0.55 + font * 0.6;
      const top = tagTop(r.y + r.height); // under the box, or inside it at the image's bottom edge
      return (
        <g key={key}>
          <rect x={r.x} y={top} width={width} height={font * 1.2} fill={color} />
          <text x={r.x + font * 0.3} y={top + font * 0.9} fontSize={font * 0.8} fill="#fff" fontWeight="700">
            {text}
          </text>
        </g>
      );
    };
    const frame = (b: number[], color: string, dashed: boolean, key: string) =>
      b.length >= 5 ? (
        <g key={key}>
          <rect {...rect(b)} fill="none" stroke="rgb(0 0 0 / 0.55)" strokeWidth={3.5 * px} />
          <rect {...rect(b)} fill="none" stroke={color} strokeWidth={2 * px} strokeDasharray={dashed ? dashes("7 5") : undefined} />
        </g>
      ) : null;
    return (
      <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" className="changes">
        {changes.removed.map((i) => before[i]?.length >= 5 && [frame(before[i], "#e5484d", true, `r${i}`), tag(before[i], "지움", "#e5484d", `rt${i}`)])}
        {changes.moved.map(([i, j]) => [frame(before[i], "#5fb3ff", true, `m${i}`), frame(after[j], "#2f8fff", false, `mn${j}`), tag(after[j], "옮김", "#2f8fff", `mt${j}`)])}
        {changes.reclassed.map(([i, j]) =>
          after[j]?.length >= 5
            ? [frame(after[j], "#f5a524", false, `c${j}`), tag(after[j], `${className(before[i][0])} → ${className(after[j][0])}`, "#d4860b", `ct${j}`)]
            : null,
        )}
        {changes.added.map((j) => after[j]?.length >= 5 && [frame(after[j], "#30a46c", false, `a${j}`), tag(after[j], "추가", "#30a46c", `at${j}`)])}
      </svg>
    );
  };
  // ---- two people's labels of one image, one over the other: one's own as always (solid), theirs dashed, and a tag
  // on each that only one of them has
  const both = theirs && editing ? versus(boxes, theirs.boxes) : null;
  const theirClasses = theirs?.item.edit.classes ?? classes;
  const nameIn = (list: LabelClass[], b: number[]) => (isPlace(b) ? PLACE_NAME : (list.find((c) => c.id === b[0])?.name ?? String(b[0])));
  const drawBoth = () => {
    if (!both) return null;
    const rect = (b: number[]) => ({ x: (b[1] - b[3] / 2) * w, y: (b[2] - b[4] / 2) * h, width: b[3] * w, height: b[4] * h });
    const tag = (x: number, y: number, text: string, color: string, dashed: boolean) => (
      <>
        <rect
          x={x}
          y={y}
          width={text.length * font * 0.66 + font * 0.6}
          height={font * 1.35}
          fill={color}
          stroke={dashed ? "#fff" : "none"}
          strokeWidth={1.5 * px}
          strokeDasharray={dashed ? dashes("4 3") : undefined}
        />
        <text x={x + font * 0.3} y={y + font} fontSize={font * 0.95} fill="#fff" fontWeight="700">
          {text}
        </text>
      </>
    );
    return (
      <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" className="both">
        {both.theirs
          .filter((b) => b.length >= 5)
          .map((b, i) => {
            const r = rect(b);
            const outline = task === "segment" && !isPlace(b) ? b.slice(5) : [];
            const points = outline.map((v, k) => (k % 2 === 0 ? v * w : v * h)).join(" ");
            const line = (stroke: string, width: number, dash?: string) =>
              outline.length >= 6 ? (
                <polygon points={points} fill="none" stroke={stroke} strokeWidth={width * px} strokeDasharray={dash} />
              ) : (
                <rect {...r} fill="none" stroke={stroke} strokeWidth={width * px} strokeDasharray={dash} />
              );
            return (
              <g key={`t${i}`}>
                {line("rgb(0 0 0 / 0.75)", 5)}
                {line("#fff", 2.5, dashes("8 6"))}
                {task === "pose" &&
                  !isPlace(b) &&
                  keypointList(b).map(([x, y, v], k) => v > 0 && <circle key={k} cx={x * w} cy={y * h} r={4 * px} fill="#000" stroke="#fff" strokeWidth={1.5 * px} />)}
                {tag(r.x, tagTop(r.y + r.height), `상대 · ${nameIn(theirClasses, b)}`, "rgb(20 26 34 / 0.92)", true)}
              </g>
            );
          })}
        {both.mine
          .filter((b) => b.length >= 5)
          .map((b, i) => {
            const r = rect(b);
            return (
              <g key={`m${i}`}>
                {isPlace(b) && <rect {...r} fill="none" stroke="#fff" strokeWidth={2 * px} />}
                {tag(r.x, Math.max(0, r.y - font * 1.35), `내 것 · ${nameIn(classes, b)}`, colorHere(b[0]), false)}
              </g>
            );
          })}
      </svg>
    );
  };
  /** A model's predictions over the image: dashed (each run its own dash and letter), with how sure it was. */
  const drawPredictions = (labels: number[][], scores: number[], style: RunStyle = RUN_STYLES[0]) => (
    <svg key={style.letter} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" className="predictions">
      {labels.map((b, i) => {
        if (b.length < 5 || (scores[i] ?? 0) < minScore) return null;
        const [cls, cx, cy, bw, bh] = b;
        const color = colorOf(cls);
        const outline = task === "segment" ? b.slice(5) : [];
        const box = { x: (cx - bw / 2) * w, y: (cy - bh / 2) * h, width: bw * w, height: bh * h };
        const tag = `${style.letter} ${className(cls)} ${Math.round((scores[i] ?? 0) * 100)}%`;
        // White dashes on a dark edge: they stand apart from the labels, which are solid lines in the class colour.
        return (
          <g key={i}>
            {outline.length >= 6 &&
              [
                { stroke: "rgb(0 0 0 / 0.6)", width: 3.5 * px, dash: undefined },
                { stroke: "#fff", width: 2 * px, dash: dashes(style.dash) },
              ].map((s, n) => (
                <polygon
                  key={n}
                  points={outline.map((v, k) => (k % 2 === 0 ? v * w : v * h)).join(" ")}
                  fill="none"
                  stroke={s.stroke}
                  strokeWidth={s.width}
                  strokeDasharray={s.dash}
                />
              ))}
            <rect {...box} fill="none" stroke="rgb(0 0 0 / 0.6)" strokeWidth={3.5 * px} />
            <rect {...box} fill="none" stroke="#fff" strokeWidth={2 * px} strokeDasharray={dashes(style.dash)} />
            <rect x={box.x} y={tagTop(box.y + box.height)} width={tag.length * font * 0.5 + font * 0.5} height={font * 1.2} fill="rgb(20 26 34 / 0.85)" />
            <rect x={box.x} y={tagTop(box.y + box.height)} width={font * 0.25} height={font * 1.2} fill={color} />
            <text x={box.x + font * 0.4} y={tagTop(box.y + box.height) + font * 0.9} fontSize={font * 0.8} fill="#fff" fontWeight="600">
              {tag}
            </text>
          </g>
        );
      })}
    </svg>
  );
  // A run's predictions the labels (as they are now) do not have yet, at least as sure as asked: worth taking.
  const current = editing ? labels : revision && !foreign(revision) ? revision.boxes : [];
  // Of one object with a label drawn far off it is not one either, while that label is there as it was (검수's
  // 박스가 어긋난 라벨): taken, the object would have two labels.
  const stillThere = followLabels(foundOn.boxes, current);
  const drawnOff = (run: PredictionRun) => {
    return new Set((run.same ?? []).filter(([, j]) => stillThere[j]?.same).map(([i]) => i));
  };
  const missingOf = (run: PredictionRun, off = drawnOff(run)) =>
    (run.labels ?? [])
      .map((label, i) => ({ label, score: run.scores?.[i] ?? 0, i }))
      .filter(({ score, i }) => score >= minScore && !off.has(i))
      .filter(({ label }) =>
        task === "classify"
          ? current[0]?.[0] !== label[0]
          : !current.some((b) => b[0] === label[0] && b.length >= 5 && label.length >= 5 && iou(b, label) >= 0.5),
      )
      .sort((a, b) => b.score - a.score);

  // ---- 모델 박스로: for a label, the box a model drew for the same object: the 검수 run's own proposals, then the runs laid
  // over the image, in their order
  const shownLabels = shownRevision?.boxes ?? [];
  const canFix = Boolean(item?.edit.allowed && shapes) && (editing || (revision != null && (revision.id === item?.revision_id || revision.id === item?.edit.revision_id)));
  // the box several models draw alike is the one a label takes, wherever it is taken from
  const fitOffers: Offer[] = numbered.flatMap(({ pairs }) =>
    pairs.flatMap((p) => {
      const at = p.fit ? shownAt(p.i) : -1;
      const label = shownLabels[at];
      return label ? [{ at, box: p.b, score: p.score, who: p.fit!.who.join(" · "), over: iou(label, p.b), covers: p.covers || p.fit!.apart.length > 0 }] : [];
    }),
  );
  const offers = canFix
    ? firstOffers([
        editing || revision?.id === found.revision ? found.offers : [],
        fitOffers,
        ...[...overlays.map(({ run: r }) => r), ...(runs ?? []).filter((r) => r.op_id === atHand && !shownRuns.includes(r.op_id))].map((r) =>
          offersOf(
            { who: r.model ? `${r.model.name} v${r.model.version}` : "모델", labels: r.labels ?? [], scores: r.scores ?? [], pairs: r.pairs ?? [] },
            shownLabels,
            foundOn.boxes.map((_, j) => shownAt(j)),
            minScore,
            (b) => !isPlace(b),
            iou,
          ),
        ),
      ])
    : new Map<number, Offer>();
  /** The labels these offers are for take the models' boxes; ``back``: the label it was, instead. */
  const takeModelBoxes = (list: Offer[], back = false) => {
    const before = shownLabels;
    const next = new Map(
      list.flatMap((o) => {
        const was = before[o.at];
        if (!back) {
          ownBox.current.set(JSON.stringify(withBox(was, o)), was);
          return [[o.at, withBox(was, o)] as [number, number[]]];
        }
        const own = oldBox(o);
        return own ? [[o.at, own] as [number, number[]]] : [];
      }),
    );
    if (!next.size) return;
    let kept = -1; // one label: it stays picked when fixing starts with this
    change((current) => {
      if (editing) return current.map((b, i) => next.get(i) ?? b);
      const where = followLabels(before, current); // the version was looked at; what is fixed is the work in progress
      const out = copy(current);
      next.forEach((label, i) => {
        const at = where[i]?.at ?? -1;
        if (at >= 0) out[(kept = at)] = [out[at][0], ...label.slice(1)];
      });
      return out;
    });
    if (!editing && list.length === 1 && kept >= 0) select(kept);
  };
  /** What a label with the model's box was before: as it was here, or as the image was opened. */
  const oldBox = (o: Offer): number[] | null => {
    const label = shownLabels[o.at];
    const kept = ownBox.current.get(JSON.stringify(label));
    if (kept) return [label[0], ...kept.slice(1)];
    const j = foundOn.boxes.findIndex((_, i) => shownAt(i) === o.at);
    const first = j >= 0 ? foundOn.boxes[j] : null;
    return first && iou(first, o.box) < 0.99 ? [label[0], ...first.slice(1)] : null;
  };
  /** From a check's rows: the several models' box like any other offer, so M gives the old box back. */
  const takeFound = (pairs: BoxPair[]) => {
    const list = fitOffers.filter((o) => pairs.some((p) => p.fit && shownAt(p.i) === o.at));
    if (list.length) takeModelBoxes(list);
    else takeBoxes(pairs);
  };
  const toggleBox = (at: number | null) => {
    const o = at == null ? undefined : offers.get(at);
    if (o) takeModelBoxes([o], hasIt(o));
  };
  const pickedLabel = editing ? selected : focusBox;
  const inOneGo = allOffers(offers.values(), (at) => {
    const label = shownLabels[at];
    if (!editing && shownRevision && (boxOff(shownRevision, at) || !shownBox(shownRevision, label))) return true;
    return numbered.some((g) => g.pairs.some((p) => framesOff.has(p.key) && shownAt(p.i) === at));
  });
  const offered = pickedLabel == null ? undefined : offers.get(pickedLabel);
  // pointed at (or picked): the label and the model's box beside each other
  const beside = offers.get(hoverBox ?? pickedLabel ?? -1);
  const drawBeside = () =>
    beside && !hasIt(beside)
      ? drawFrames([{ key: "beside", box: beside.box, tag: `모델${beside.score != null ? ` ${Math.round(beside.score * 100)}%` : ""}`, model: true }], null)
      : null;

  const shown = editRevision ? [editRevision] : [revision, compare].filter((r): r is Revision => r !== null);
  const anyForeign = shown.some(foreign) && classes.length > 0;
  const editVisible = new Set(boxes.map((b, i) => (editRevision && shownBox(editRevision, b) ? i : -1)).filter((i) => i >= 0));
  const editState = saving ? "저장 중…" : dirty ? "저장 안 됨" : "저장됨";
  const picked = selected != null ? boxes[selected] : null;
  const drawTool = kind === "outline" ? "윤곽 그리기" : kind === "pose" ? "새로 그리기" : "박스 그리기";
  const canvasStyle = { transform: `translate(${pan[0]}px, ${pan[1]}px) scale(${zoom})` };
  const panCursor = grabbing ? "grabbing" : zoom > 1 && (space || !editing) ? "grab" : undefined;

  /** Where the picture offers it: over the box's upper right corner (its name is at the left), or under the box where
   * there is no room above. */
  const offerPlace = (b: number[]): React.CSSProperties => {
    const x = pan[0] + (b[1] + b[3] / 2) * fitWidth * zoom;
    const [y1, y2] = [-1, 1].map((side) => pan[1] + (b[2] + (side * b[4]) / 2) * fitHeight * zoom);
    const top = y1 >= 34 ? y1 - 32 : Math.max(0, Math.min(fitHeight - 32, y2 + 24));
    return { right: Math.min(fitWidth - 130, Math.max(0, fitWidth - x)), top };
  };

  const hint = (() => {
    if (task === "classify") return "이 이미지의 클래스를 고르세요. 숫자키 1~9로도 고르고, ← →로 저장하고 넘깁니다.";
    if (placing != null && picked) return `"${keypointNames(picked[0])[placing] ?? `점 ${placing + 1}`}" 자리를 누르세요. Esc로 그만 놓습니다.`;
    if (drawing && hiding) return "무엇인지 정할 수 없는 자리를 끌어서 그립니다. 학습할 때 회색으로 칠해 배경으로 배우지 않게 합니다.";
    if (drawing && kind === "outline")
      return sketch.length >= 3 ? "점을 더 찍거나, 첫 점을 누르거나 Enter로 닫습니다. Backspace는 마지막 점을 지웁니다." : "윤곽을 따라 눌러 점을 찍습니다.";
    if (drawing && kind === "pose") return "끌어서 박스를 그리면, 이어서 점을 차례로 놓습니다.";
    if (drawing) return "끌어서 박스를 그립니다. 아래에서 고른 클래스로 그려집니다.";
    if (picked && isPlace(picked)) return "학습할 때 회색으로 칠할 자리입니다. 라벨 박스와 겹친 곳은 칠하지 않습니다. 무엇인지 알면 아래에서 클래스를 골라 라벨로 바꿉니다.";
    if (picked && kind === "outline") return "점을 끌어 옮기고, 선을 두 번 눌러 점을 더합니다. 점을 고르고 Delete로 그 점을 지웁니다.";
    if (picked && kind === "pose") return "점을 끌어 옮깁니다. 아래 목록에서 점마다 보임 · 가려짐 · 없음을 정하고, 없는 점은 눌러서 놓습니다.";
    if (picked) return "끌어서 옮기거나 모서리로 크기를 바꿉니다. 클래스는 아래에서 바꿉니다.";
    return "라벨을 눌러 고릅니다. 휠로 확대하고, 확대한 뒤에는 스페이스나 휠 버튼을 누른 채 끌어 옮깁니다.";
  })();

  return (
    <div className={`viewer ${editing ? "editing" : ""}`} ref={frame} tabIndex={-1} role="dialog" aria-modal="true" aria-label="이미지 보기">
      <div className="viewer-stage" ref={stageRef}>
        {error && <div className="error">{error}</div>}
        {item && (
          <div
            className={`viewer-frames ${found.hot && !drawing ? "pointing" : ""}`}
            style={{ cursor: panCursor }}
            onPointerDown={panDown}
            onPointerMove={panMove}
            onPointerUp={panUp}
            onPointerCancel={panUp}
            onContextMenu={(e) => {
              if (!run || drawing) return;
              e.preventDefault();
              found.leaveOut(pointOn(e), editing);
            }}
            onMouseDown={(e) => e.button === 1 && e.preventDefault()}
          >
            {(shown.length ? shown : [null]).map((r, n) => (
              <figure key={r?.id ?? n} className="viewer-figure">
                <div className="viewer-frame" style={frameStyle}>
                  <div className="viewer-canvas" style={canvasStyle}>
                    {/* the thumbnail at once, the original over it as soon as it is here */}
                    {item.thumb_url && full !== "ok" && <img src={item.thumb_url} alt="" className="placeholder" />}
                    {item.image_url && full !== "error" && (
                      <img
                        key={item.image_url}
                        src={item.image_url}
                        alt={item.file_name}
                        className={full === "ok" ? "" : "loading"}
                        draggable={false}
                        onLoad={() => setFull("ok")}
                        onError={() => setFull("error")}
                      />
                    )}
                    {(showPlaces || editing) && r && task !== "classify" && drawPlaces(r)}
                    {(showLabels || editing) && r && task !== "classify" && drawBoxes(r)}
                    {showPred && !both && n === 0 && task !== "classify" && overlays.map(({ run, style }) => drawPredictions(run.labels ?? [], run.scores ?? [], style))}
                    {anyFound && showFlagged && !both && n === 0 && item && drawChecks(r?.boxes ?? null)}
                    {run && showFlagged && !both && n === 0 && shapes && drawFrames(found.frames(editing || revision?.id === found.revision), found.hot || null)}
                    {n === 0 && !both && drawBeside()}
                    {hoverMissing &&
                      !both &&
                      n === 0 &&
                      task !== "classify" &&
                      drawFrames([{ key: "hover", box: hoverMissing.box, tag: hoverMissing.tag }], "hover")}
                    {both && n === 0 && shapes && drawBoth()}
                    {showDiff && !both && changeCount > 0 && n === 0 && baseRevision && afterLabels && drawChanges(baseRevision.boxes, afterLabels)}
                    {editing && shapes && fitWidth > 0 && (
                      <EditLayer
                        width={w}
                        height={h}
                        task={task}
                        boxes={boxes}
                        visible={editVisible}
                        selected={selected}
                        point={point}
                        drawing={drawing}
                        sketch={sketch}
                        placing={placing}
                        drawClass={hiding ? NO_CLASS : drawClass}
                        plain={hiding}
                        keypointCount={keypointNames(drawClass).length}
                        scale={w / (fitWidth * zoom)}
                        ignore={space || grabbing}
                        colorOf={colorHere}
                        onSelect={(i, at = null) => select(i, at)}
                        onChange={setBoxes}
                        onCommit={commit}
                        onSketch={setSketch}
                        onClose={closeSketch}
                        onDrawn={(i) => {
                          select(i);
                          if (kind === "pose" && !hiding && keypointNames(drawClass).length) setPlacing(0);
                        }}
                        onPlaced={setPlacing}
                      />
                    )}
                  </div>
                  {/* outside the zoomed canvas: it keeps its size */}
                  {n === 0 && offered && pickedLabel != null && !drawing && !both && (
                    <button
                      className="small box-offer"
                      style={offerPlace(shownLabels[pickedLabel])}
                      onPointerDown={(e) => e.stopPropagation()}
                      onClick={() => toggleBox(pickedLabel)}
                      disabled={hasIt(offered) && !oldBox(offered)}
                      title={`${offered.who}이(가) 이 물체에 그린 박스 · 겹침 ${offered.over.toFixed(2)}${offered.covers ? " · 옆 물체까지 덮습니다" : ""}`}
                    >
                      {boxWords(offered, oldBox(offered) !== null)} <kbd>M</kbd>
                    </button>
                  )}
                  {(showLabels || editing) && r && task === "classify" && classBadge(r)}
                  {both && n === 0 && !shapes && (
                    <span className="class-badge predicted" style={{ top: "46px" }}>
                      상대 · {theirs?.boxes.length ? nameIn(theirClasses, theirs.boxes[0]) : "클래스 없음"}
                    </span>
                  )}
                  {showPred &&
                    !both &&
                    n === 0 &&
                    task === "classify" &&
                    overlays.map(
                      ({ run, style }, k) =>
                        run.labels?.[0] &&
                        (run.scores?.[0] ?? 0) >= minScore && (
                          <span
                            key={run.op_id}
                            className="class-badge predicted"
                            style={{ color: colorOf(run.labels[0][0]), top: `${46 + k * 30}px` }}
                          >
                            {style.letter} {className(run.labels[0][0])} {Math.round((run.scores?.[0] ?? 0) * 100)}%
                          </span>
                        ),
                    )}
                </div>
                {pair && r && (
                  <figcaption>
                    <strong>{revisionName(r)}</strong> · {r.state === "labelled" ? `박스 ${visible(r).length}개` : STATE_LABEL[r.state]} ·{" "}
                    클래스 {r.label_space.classes}개
                    {n === 1 && (
                      <button className="link" onClick={() => setCompareId(null)}>
                        닫기
                      </button>
                    )}
                  </figcaption>
                )}
              </figure>
            ))}
          </div>
        )}
        {item && full === "loading" && item.image_local === false && (
          <div className="viewer-note">원본을 이미지가 있는 서버에서 받는 중… (받은 뒤에는 바로 열림)</div>
        )}
        {item && full === "error" && (
          <div className="viewer-note">원본을 받지 못해 썸네일로 보여 줍니다 (서버가 꺼져 있거나 파일이 바뀌었을 수 있음).</div>
        )}
        <div className="viewer-nav">
          <button className="icon-btn" onClick={() => void go(index - 1)} disabled={index === 0 || saving} aria-label="이전">
            ‹
          </button>
          <span className="num">
            {(index + 1).toLocaleString()} / {Math.max(total, index + 1).toLocaleString()}
          </span>
          <button className="icon-btn" onClick={() => void go(index + 1)} disabled={(index >= total - 1 && !mayHaveLeft) || saving} aria-label="다음">
            ›
          </button>
          <span className="zoom-controls">
            <button className="icon-btn" onClick={() => zoomAt(1 / 1.4)} disabled={zoom <= 1} aria-label="축소" title="축소 (−, 휠)">
              −
            </button>
            <button className="zoom-level" onClick={fit} title="화면에 맞추기 (0)">
              {Math.round(zoom * 100)}%
            </button>
            <button className="icon-btn" onClick={() => zoomAt(1.4)} disabled={zoom >= MAX_ZOOM} aria-label="확대" title="확대 (+, 휠)">
              +
            </button>
          </span>
        </div>
      </div>

      <aside className="viewer-panel">
        <header>
          <strong title={item?.file_name}>{item?.file_name ?? "…"}</strong>
          {item && (
            <a
              className="btn small"
              href={`#/infer/item/${releaseId}-${item.id}`}
              title="이 이미지를 모델에 넣어 봅니다"
            >
              추론
            </a>
          )}
          <button className="icon-btn" onClick={close} aria-label="닫기">
            <Icon name="x" />
          </button>
        </header>

        {item && (qaTitle || groups.length > 0) && (
          <section className="qa-panel">
            <div className="eyebrow">검수{groups.length > 1 ? ` · 검사 ${groups.length}개` : ""}</div>
            {run ? (
              <RunFound
                basis={run}
                {...found.panel}
                allowed={Boolean(item.edit.allowed && shapes)}
                classes={classes}
                colorOf={colorHere}
                onLetBe={qaCheck || qaLetBe ? undefined : (check) => void judge(check)}
                letBeWord={letBeWord}
              />
            ) : (
              groups.length === 0 && <strong>{qaTitle}</strong>
            )}
            {numbered.map(({ group: g, predicted, labels: ls, pairs, solved, left }) => (
              <div key={g.key} className={`qa-group ${groups.length > 1 ? "several" : ""}`}>
                <div className="qa-group-head">
                  <span>
                    <strong>{g.title}</strong>
                    {g.note && pairs.length === 0 && solved === 0 && <span className="muted"> · {g.note}</span>}
                    {solved > 0 && left > 0 && <span className="muted"> · 남은 것 {left}개</span>}
                  </span>
                  {!qaCheck && qaTitles && left > 0 && (
                    <button
                      className="small"
                      onClick={() => void judge(g.check)}
                      disabled={judging || saving}
                      title="이 검사에 대해서는 라벨이 맞습니다: 이 라벨이 그대로인 동안 다음 버전에서도 세지 않습니다"
                    >
                      <Icon name="check" size={12} /> {letBeWord} {theOne === g.check && <kbd>O</kbd>}
                    </button>
                  )}
                </div>
                {pairs.length > 0 && (
                  <ol
                    className="qa-labels qa-pairs"
                    onMouseLeave={() => {
                      setHoverFrame(null);
                      setHoverBox(null);
                    }}
                  >
                    {pairs.map((p) => {
                      const b = foundOn.boxes[p.i];
                      if (!b) return null;
                      const at = shownAt(p.i);
                      const sized = (x: number[]) => `${Math.round(x[3] * w)}×${Math.round(x[4] * h)}`;
                      return (
                        <li
                          key={p.key}
                          className={`${framesOff.has(p.key) ? "off" : ""} ${hoverFrame === p.key ? "lit" : ""} ${
                            at >= 0 && (editing ? selected : focusBox) === at ? "picked" : ""
                          }`}
                          onMouseEnter={() => {
                            setHoverFrame(p.key);
                            setHoverBox(at >= 0 ? at : null);
                          }}
                          onClick={() => {
                            if (at < 0) return;
                            if (editing) select(at);
                            else setFocusBox(focusBox === at ? null : at);
                          }}
                          title={`라벨 ${sized(b)} · 모델 ${sized(p.b)} (${Math.round(p.score * 100)}%)${p.fit ? `\n${p.fit.who.join(" · ")}` : ` · 겹침 ${p.iou.toFixed(2)}`}`}
                        >
                          <span className="qa-number">{p.n}</span>
                          <i className="class-dot" style={{ background: colorOf(b[0]) }} />
                          <strong>{className(b[0])}</strong>
                          {p.fit ? (
                            <FitTag found={p.fit} />
                          ) : (
                            <span className="muted small">
                              모델 {Math.round(p.score * 100)}% · 겹침 {p.iou.toFixed(2)}
                            </span>
                          )}
                          {item.edit.allowed && (
                            <button
                              className="small qa-swap"
                              disabled={!p.open}
                              onClick={(e) => {
                                e.stopPropagation();
                                takeFound([p]);
                              }}
                              title="이 라벨의 박스를 모델이 그린 박스로 바꿉니다 (클래스는 그대로)"
                            >
                              {p.open ? "모델 박스로" : nowLabels.some((x) => x.length >= 5 && iou(x, p.b) > 0.99) ? "모델 박스" : "해결함"}
                            </button>
                          )}
                          {frameEye(p.key, p.n)}
                          {p.fit && p.open && <FitLines found={p.fit} sides={sidesOff(b, p.b, w, h)} />}
                          {p.covers && !p.fit && (
                            <span className="small qa-inside qa-covers">
                              모델 박스가 라벨이 있는 옆 물체까지 덮음: 둘을 하나로 본 것일 수 있어 한 번에 바꿀 때는 뺌
                            </span>
                          )}
                          {p.inside > 0 && !p.covers && (
                            <span className="muted small qa-inside">
                              {p.inside === 1 ? "모델 박스가 라벨 안에 거의 들어 있음" : "라벨이 모델 박스 안에 거의 들어 있음"}: 가려진 부분까지
                              그리는지, 보이는 부분만 그리는지의 차이일 수 있음
                            </span>
                          )}
                        </li>
                      );
                    })}
                  </ol>
                )}
                {item.edit.allowed &&
                  (() => {
                    // those not changed yet, without the rows turned off by their eye and boxes around two objects
                    const left = pairs.filter((p) => p.open && !p.covers && !p.fit?.apart.length && !framesOff.has(p.key));
                    return left.length > 1 ? (
                      <button className="link small" onClick={() => takeFound(left)} title="눈으로 끈 줄과, 모델 박스가 옆 물체까지 덮거나 따로 둔 줄은 바꾸지 않습니다">
                        {left.length < pairs.length ? `${left.length}개를 한 번에` : `${left.length}개 모두`} 모델 박스로
                      </button>
                    ) : null;
                  })()}
                {predicted.length > 0 && (
                  <ol className="qa-labels" onMouseLeave={() => setHoverFrame(null)}>
                    {predicted.map((p) => (
                      <li
                        key={p.key}
                        className={`${framesOff.has(p.key) ? "off" : ""} ${hoverFrame === p.key ? "lit" : ""}`}
                        onMouseEnter={() => setHoverFrame(p.key)}
                      >
                        <span className="qa-number">{p.n}</span>
                        <i className="class-dot" style={{ background: colorOf(p.b[0]) }} />
                        <strong>{className(p.b[0])}</strong>
                        <span className="muted small">{Math.round(p.score * 100)}%</span>
                        {p.b.length >= 5 && (
                          <span className="muted small qa-where">
                            {placeOf(p.b[1], p.b[2])} · {Math.round(p.b[3] * w)}×{Math.round(p.b[4] * h)}
                          </span>
                        )}
                        {item.edit.allowed && (
                          <button className="small" onClick={() => takePredictions([p.b])} title="이 예측을 라벨로 넣습니다">
                            라벨로
                          </button>
                        )}
                        {frameEye(p.key, p.n)}
                      </li>
                    ))}
                  </ol>
                )}
                {predicted.length > 1 && item.edit.allowed && (
                  <button className="link small" onClick={() => takePredictions(predicted.map((p) => p.b))}>
                    모두 라벨로 넣기
                  </button>
                )}
                {ls.length > 0 && (
                  <ol
                    className="qa-labels"
                    onMouseLeave={() => {
                      setHoverFrame(null);
                      setHoverBox(null);
                    }}
                  >
                    {ls.map((l) => {
                      const b = foundOn.boxes[l.i];
                      if (!b) return null;
                      const at = shownAt(l.i);
                      return (
                        <li
                          key={l.key}
                          className={`${framesOff.has(l.key) ? "off" : ""} ${hoverFrame === l.key ? "lit" : ""} ${
                            at >= 0 && (editing ? selected : focusBox) === at ? "picked" : ""
                          }`}
                          onMouseEnter={() => {
                            // on the image: this frame (and its label) stands out
                            setHoverFrame(l.key);
                            setHoverBox(at >= 0 ? at : null);
                          }}
                          onClick={() => {
                            // the same label picked in the label list below (it scrolls there), as a click there does
                            if (at < 0) return;
                            if (editing) select(at);
                            else setFocusBox(focusBox === at ? null : at);
                          }}
                          title="이 라벨을 고릅니다: 이미지와 아래 라벨 목록에서 표시됩니다 (다시 누르면 풀기)"
                        >
                          <span className="qa-number">{l.n}</span>
                          <i className="class-dot" style={{ background: colorOf(b[0]) }} />
                          <strong>{className(b[0])}</strong>
                          {b.length >= 5 && (
                            <span className="muted small qa-where">
                              {placeOf(b[1], b[2])} · {Math.round(b[3] * w)}×{Math.round(b[4] * h)}
                            </span>
                          )}
                          {frameEye(l.key, l.n)}
                        </li>
                      );
                    })}
                  </ol>
                )}
                {solved > 0 && left === 0 && (
                  <div className="qa-solved small">
                    <Icon name="check" size={13} />
                    <span>
                      {editing && dirty
                        ? "해결됨: 저장하면 작업 중에 들어갑니다"
                        : inDraft
                          ? "해결됨"
                          : "작업 중에서 해결됨: 이 버전의 라벨은 그대로이고, 다음 버전에 들어갑니다"}
                    </span>
                  </div>
                )}
              </div>
            ))}
            {anyFound && (
              <p className="muted small">
                이미지 위에 같은 번호로 노란 테두리를 쳤습니다{groups.length > 1 ? "(검사마다 이어지는 번호)" : ""}. 줄에 마우스를 올리면 그 자리가
                보이고, 라벨 줄을 누르면 그 라벨이 골라지며, 눈으로 하나씩 끕니다.
                {anyPairs && " 어긋난 박스는 라벨이 노란 실선, 같은 물체를 모델이 그린 박스가 파란 점선입니다."}
                {numbered.some((g) => g.predicted.length > 0) && " 모델 박스는 라벨이 빠졌으면 \"라벨로\"로 넣고, 없는 물체면 \"문제 없음\"으로 둡니다."}
                {framesOff.size > 0 && (
                  <>
                    {" "}
                    <button className="link small" onClick={() => setFramesOff(new Set())}>
                      끈 {framesOff.size}개 다시 보이기
                    </button>
                  </>
                )}
              </p>
            )}
            {allDone && (
              <div className="qa-judge">
                <span className="muted small">{foundNothing ? "지금 라벨에서는 걸린 것이 없습니다" : "걸린 것을 모두 고쳤습니다"}</span>
                <span className="spacer" />
                <button
                  className="small"
                  onClick={() => void nextFixed()}
                  disabled={judging || saving}
                  title={`${dirty ? "작업 중에 저장하고 " : ""}다음 이미지로 넘어갑니다.${inDraft ? " 이 이미지는 목록에서 빠집니다" : ""}`}
                >
                  <Icon name="check" size={12} /> {dirty ? "저장하고 다음" : "다음"} <kbd>O</kbd>
                </button>
              </div>
            )}
            {qaCheck && groups.length <= 1 && !allDone && (qaLetBe || !allSolved) && (
              qaLetBe ? (
                <div className="qa-judge">
                  <span className="small">
                    문제 없음 · {letBe?.by ?? "?"}
                    {letBe?.note ? ` · ${letBe.note}` : ""}
                  </span>
                  <span className="spacer" />
                  <button className="small" onClick={() => void judge()} disabled={judging || saving} title="이 검사에 다시 걸리게 합니다">
                    다시 검사에 넣기 <kbd>O</kbd>
                  </button>
                </div>
              ) : (
                <div className="qa-judge">
                  <input
                    value={letBeNote}
                    onChange={(e) => setLetBeNote(e.target.value)}
                    onKeyDown={(e) => e.stopPropagation()}
                    placeholder="이유(선택): 예) 실제로 겹친 두 물체"
                    aria-label="문제 없음의 이유"
                  />
                  <button
                    className="small"
                    onClick={() => void judge()}
                    disabled={judging || saving}
                    title={`${dirty ? "고친 것을 작업 중에 저장합니다. 남은 것은 라벨이" : "라벨이"} 맞습니다: 이 라벨이 그대로인 동안 다음 버전에서도 세지 않습니다`}
                  >
                    <Icon name="check" size={12} /> {letBeWord} <kbd>O</kbd>
                  </button>
                </div>
              )
            )}
          </section>
        )}

        {item && labeling && (
          <section className="labeling-panel">
            <div className="eyebrow">
              {labeling.mode === "review" ? "확인" : "라벨링"} · {labeling.name} · 일감 {labeling.part + 1}
            </div>
            {progress && (
              <div className="small">
                {labeling.review
                  ? `승인 ${progress.states.approved ?? 0} · 확인 대기 ${progress.states.labelled ?? 0} · 돌려받음 ${progress.states.rejected ?? 0} · 남음 ${progress.states.todo ?? 0}`
                  : `끝남 ${(progress.states.approved ?? 0) + (progress.states.labelled ?? 0)} / ${progress.size}`}
              </div>
            )}
            {inSet && (
              <div>
                이 이미지: <span className={`tag set-tag set-${inSet.state}`}>{SET_STATE_LABEL[inSet.state]}</span>
              </div>
            )}
            {inSet?.note && <div className="notice small">돌려받은 이유: {inSet.note}</div>}
            {labeling.instructions && (
              <details className="instructions" open={labeling.mode === "label"}>
                <summary>지시문</summary>
                <p className="note small">{labeling.instructions}</p>
              </details>
            )}
            {ended === index ? (
              <PartEnd setId={labeling.setId} part={labeling.part} mode={labeling.mode} onGo={go} />
            ) : labeling.mode === "label" ? (
              <button className="primary" onClick={() => void finishAndNext()} disabled={saving}>
                완료하고 다음 <kbd>Enter</kbd>
              </button>
            ) : (
              <div className="row-actions">
                <button className="primary" onClick={() => void reviewItem(true)} disabled={saving}>
                  승인 <kbd>A</kbd>
                </button>
                <button className="danger" onClick={() => void reviewItem(false)} disabled={saving}>
                  돌려보내기 <kbd>R</kbd>
                </button>
              </div>
            )}
          </section>
        )}

        {item && !editing && revision && revision.source.startsWith("model:") && (
          <section className="model-labels">
            <div className="notice small">
              지금 라벨은 <strong>모델이 그린 것</strong>입니다 ({revision.source.slice(6)}
              {/ v\d+$/.test(revision.source) ? ", 오토라벨에서 확신도가 높아 바로 넣음" : ", 오토라벨로 넣음"}). 아직 사람이
              확인하지 않았습니다. 고치면 사람이 고친 라벨이 됩니다.
            </div>
          </section>
        )}

        {item && !editing && (
          <section className="edit-entry">
            {item.edit.allowed ? (
              <button className="primary edit-start" onClick={beginEdit}>
                <Icon name="edit" size={14} />
                라벨 고치기 <kbd>E</kbd>
              </button>
            ) : (
              <p className="muted small">
                {item.edit.reason}{" "}
                {item.edit.latest && item.edit.latest.id !== releaseId && (
                  <a href={`#/datasets/${item.edit.latest.id}`} onClick={closeIfHere}>
                    {item.edit.latest.version} 열기
                  </a>
                )}
              </p>
            )}
            {item.edit.fixed && !inDraft && item.edit.revision_id !== revisionId && (
              <p className="notice small">
                작업 중에서 고친 라벨이 있습니다.{" "}
                <button className="link" onClick={() => setRevisionId(item.edit.revision_id)}>
                  보기
                </button>
              </p>
            )}
            {item.edit.own && !labeling && (
              <button
                className="link small give-origin"
                onClick={() => void giveOrigin()}
                title={`이 이미지의 라벨을 원본(${item.edit.own.origin})의 작업 중에도 넣습니다. 그 원본으로 만든 다른 데이터셋에도 쓰일 라벨일 때만 누르세요`}
              >
                이 라벨을 원본({item.edit.own.origin})에도 넣기
              </button>
            )}
            {note && <div className={note.kind === "saved" ? "notice ok small" : "error small"}>{note.text}</div>}
            {item.embedded && item.project_id && (
              <a
                className="btn edit-similar"
                href={`#/explore/project/${item.project_id}?like=${item.id}`}
                onClick={closeIfHere}
                title="이미지 탐색에서 이 이미지와 비슷한 이미지를 프로젝트의 모든 데이터셋에서 찾습니다"
              >
                <Icon name="eye" size={14} />
                비슷한 이미지 찾기
              </a>
            )}
          </section>
        )}

        {item && editing && (
          <section className="edit-panel">
            <div className="edit-head">
              <div className="eyebrow">라벨 고치기</div>
              <span className={`edit-state ${dirty ? "dirty" : ""}`}>{editState}</span>
            </div>
            {theirs && both && (
              <div className="both-panel" role="group" aria-label="두 사람의 라벨" ref={bothPanel}>
                <strong>{theirs.who === "다른 사람" ? theirs.who : `${theirs.who}님`}이 이 이미지를 먼저 고쳤습니다</strong>
                <p className="small">두 라벨을 이미지에 겹쳐 놓았습니다. 내 라벨은 그대로 있습니다. 어느 것을 남길지 고르세요.</p>
                <ul className="both-key small">
                  <li>
                    <svg width="26" height="12" aria-hidden>
                      <line x1="1" y1="6" x2="25" y2="6" stroke="currentColor" strokeWidth="2.5" />
                    </svg>
                    <b>내 것</b> {task === "classify" ? (labels.length ? nameIn(classes, labels[0]) : "클래스 없음") : `라벨 ${labels.length}개 · 실선`}
                  </li>
                  <li>
                    <svg width="26" height="12" aria-hidden>
                      <line x1="1" y1="6" x2="25" y2="6" stroke="currentColor" strokeWidth="2.5" strokeDasharray="5 3" />
                    </svg>
                    <b>상대</b>{" "}
                    {task === "classify"
                      ? theirs.boxes.length
                        ? nameIn(theirClasses, theirs.boxes[0])
                        : "클래스 없음"
                      : `라벨 ${labelsOf(theirs.boxes).length}개 · 점선`}
                  </li>
                </ul>
                {shapes && (
                  <p className="muted small">
                    {[
                      both.onlyMine > 0 && `내 것에만 ${both.onlyMine}`,
                      both.onlyTheirs > 0 && `상대 것에만 ${both.onlyTheirs}`,
                      both.moved > 0 && `자리가 다름 ${both.moved}`,
                      both.reclassed > 0 && `클래스가 다름 ${both.reclassed}`,
                      both.same > 0 && `둘 다 같음 ${both.same}`,
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                  </p>
                )}
                <div className="row-actions">
                  <button className="primary" onClick={() => void save(true)} disabled={saving}>
                    내 것으로 저장
                  </button>
                  <button onClick={takeTheirs} disabled={saving}>
                    상대 것 쓰기
                  </button>
                </div>
                <p className="muted small">상대 것을 써도 되돌리기를 누르면 내 라벨이 돌아옵니다.</p>
              </div>
            )}
            <p className="muted small">
              {inDraft ? "작업 중에 저장됩니다." : "저장하면 데이터셋의 작업 중에 모입니다. 이 버전은 그대로 남습니다."}
            </p>
            {item.edit.home && (
              <p className="notice small mix-notice">
                여러 데이터셋에서 골라 만든 버전입니다{item.edit.home.name ? ` (이 이미지는 ${item.edit.home.name}의 것)` : ""}. 여기서 고친 라벨은
                이 데이터셋에만 있고, 원래 데이터셋에는 저절로 들어가지 않습니다.
              </p>
            )}
            {shapes && (
              <div className="segmented tool-switch" role="group" aria-label="도구">
                <button className={!drawing ? "active" : ""} onClick={() => toggleDrawing(false)} aria-pressed={!drawing}>
                  고르기 <kbd>V</kbd>
                </button>
                <button className={drawing && !hiding ? "active" : ""} onClick={() => toggleDrawing(true)} aria-pressed={drawing && !hiding}>
                  {drawTool} <kbd>B</kbd>
                </button>
                <button
                  className={drawing && hiding ? "active" : ""}
                  onClick={() => toggleDrawing(true, true)}
                  aria-pressed={drawing && hiding}
                  title="무엇인지 정할 수 없는 자리: 학습할 때 회색으로 칠합니다"
                >
                  가릴 곳 <kbd>H</kbd>
                </button>
              </div>
            )}
            <div className="muted small edit-hint">{hint}</div>
            {prefilled?.item === item.id && (
              <div className="notice small autolabel-start">
                {prefilled.model}이 그린 라벨 {prefilled.n}개에서 시작합니다. 틀린 것을 고치고 저장하세요.{" "}
                <button
                  className="link small"
                  onClick={() => {
                    setBoxes(places);
                    setPrefilled({ ...prefilled, n: 0 });
                  }}
                >
                  모두 지우고 처음부터
                </button>
              </div>
            )}
            {drawing && kind === "outline" && sketch.length >= 3 && (
              <button className="small" onClick={closeSketch}>
                윤곽 닫기 <kbd>Enter</kbd>
              </button>
            )}
            <ClassPicker
              classes={classes}
              current={task === "classify" ? (boxes[0]?.[0] ?? null) : picked ? (isPlace(picked) ? null : picked[0]) : hiding ? null : drawClass}
              colorOf={colorOf}
              onPick={pickClass}
              onAdd={addClasses}
            />
            {unseen.length > 0 && (
              <p className="muted small">
                이 이미지에서 아직 찾아보지 않은 클래스: {unseen.slice(0, 5).map((c) => c.name).join(", ")}
                {unseen.length > 5 ? ` 외 ${unseen.length - 5}개` : ""}. 있으면 그리고, 없으면 그대로 저장하세요.
              </p>
            )}
            {kind === "pose" && picked && !isPlace(picked) && keypointList(picked).length > 0 && (
              <div>
                <div className="eyebrow">점</div>
                <KeypointList
                  names={keypointNames(picked[0])}
                  points={keypointList(picked)}
                  picked={point}
                  placing={placing}
                  colorOf={colorOf(picked[0])}
                  onPick={(i) => {
                    setPoint(i);
                    setPlacing(null);
                  }}
                  onSeen={setSeen}
                  onPlace={(i) => {
                    toggleDrawing(false);
                    setPlacing(i);
                  }}
                />
              </div>
            )}
            {kind === "outline" && picked && !isPlace(picked) && (
              <p className="muted small">윤곽 점 {outlineOf(picked).length}개{point != null && ` · ${point + 1}번 점 고름`}</p>
            )}
            <div className="row-actions">
              <button onClick={undoStep} disabled={!undo.length} title="Ctrl+Z">
                되돌리기
              </button>
              <button onClick={redoStep} disabled={!redo.length} title="Ctrl+Shift+Z">
                다시 하기
              </button>
              {selected != null && point != null && kind === "outline" && (
                <button onClick={removePoint} title="Delete">
                  점 지우기
                </button>
              )}
              {selected != null && (
                <button onClick={removeSelected} title={point == null ? "Delete" : undefined}>
                  {task === "classify" ? "지우기" : picked && isPlace(picked) ? "가릴 곳 지우기" : "라벨 지우기"}
                </button>
              )}
              {picked && shapes && !isPlace(picked) && (
                <button onClick={hideSelected} title="무엇인지 정할 수 없는 물체면: 라벨에서 빼고 학습할 때 회색으로 칠합니다 (H)">
                  가릴 곳으로
                </button>
              )}
              {picked && isPlace(picked) && (
                <button onClick={() => labelPlace(placeClass(picked) >= 0 ? placeClass(picked) : drawClass)} title="이 자리를 라벨로 바꿉니다">
                  라벨로 ({className(placeClass(picked) >= 0 ? placeClass(picked) : drawClass)})
                </button>
              )}
              {task !== "classify" && (
                <button onClick={toBackground} disabled={!labels.length} title="라벨을 모두 지우고 '찾을 것이 없는 이미지'로">
                  배경으로
                </button>
              )}
            </div>
            {note && (
              <div className={note.kind === "saved" ? "notice ok small" : "error small"}>
                {note.text}
                {note.kind === "away" && (
                  <div className="row-actions">
                    <button onClick={() => void save()} disabled={saving}>
                      다시 저장
                    </button>
                  </div>
                )}
              </div>
            )}
            <div className="edit-actions">
              <button
                className="primary"
                onClick={() => void save()}
                disabled={saving || Boolean(both) || (!dirty && !unseen.length)}
                title={both ? "위에서 어느 라벨을 남길지 먼저 고르세요" : undefined}
              >
                저장 <kbd>Ctrl S</kbd>
              </button>
              <button onClick={stopEdit}>그만 고치기</button>
            </div>
            {item.edit.fixed && item.edit.draft_id && (
              <button className="link small" onClick={() => void revertImage()}>
                이 이미지를 바탕 버전의 라벨로 되돌리기
              </button>
            )}
            <p className="muted small">← → 저장하고 넘기기 · Esc 고르기 풀기 · Ctrl+C / Ctrl+V 복사 · 휠 확대 · 0 맞추기</p>
          </section>
        )}

        {item && !editing && shapes && hiddenNow.length > 0 && (
          <section className="places-panel">
            <div className="eyebrow">가릴 곳 {hiddenNow.length}개</div>
            <p className="muted small">
              무엇인지 정하지 못한 자리입니다. 학습하고 평가할 때 회색으로 칠한 사본을 써서 배경으로 배우지 않게 합니다. 라벨 박스와 겹친 부분은
              남기고(다른 클래스의 박스 안에 든 자리는 칠함), 원본 이미지는 그대로입니다.
            </p>
          </section>
        )}

        {item && placesMoved && (
          <section className="change-panel">
            <div className="eyebrow">가릴 곳 · 바탕 버전과 비교</div>
            <div className="small">
              {placesChanged.added > 0 && <>추가 <strong>{placesChanged.added}</strong></>}
              {placesChanged.added > 0 && placesChanged.removed > 0 && " · "}
              {placesChanged.removed > 0 && <>뺌 <strong>{placesChanged.removed}</strong></>}
            </div>
          </section>
        )}

        {item && baseRevision && afterLabels && (
          <section className="change-panel">
            <div className="eyebrow">바뀐 것 · {withWa(item.versus?.version ?? "바탕 버전")} 비교</div>
            {changeCount === 0 ? (
              <p className="muted small">{item.versus ? item.versus.version : "바탕 버전"}의 라벨과 같습니다.</p>
            ) : (
              <>
                <div className="small">
                  {(Object.keys(CHANGE_LABEL) as (keyof typeof CHANGE_LABEL)[])
                    .filter((k) => changes && changes[k].length > 0)
                    .map((k, n) => (
                      <span key={k} className={`change-${k}`}>
                        {n > 0 && " · "}
                        {CHANGE_LABEL[k]} <strong>{changes?.[k].length}</strong>
                      </span>
                    ))}
                </div>
                <label className="check">
                  <input type="checkbox" checked={showDiff} onChange={(e) => setShowDiff(e.target.checked)} /> 바뀐 것 보기 <kbd>D</kbd>
                </label>
              </>
            )}
          </section>
        )}

        {item && runs && (runs.length > 0 || checkOp) && (
          <section className="prediction-panel">
            <div className="eyebrow">모델 예측 · 이 이미지를 예측한 실행 {runs.length}개</div>
            {checkOp && !pred && <p className="muted small">이 이미지는 정렬에 쓴 평가에 들지 않았습니다.</p>}
            {runs.length > 0 && (
              <>
                <label className="check">
                  <input type="checkbox" checked={showPred} onChange={(e) => setShowPred(e.target.checked)} /> 예측 겹쳐 보기{" "}
                  <kbd>P</kbd>
                  <span className="muted small"> · 라벨은 실선, 예측은 점선 (셋까지)</span>
                </label>
                <div className="pred-runs">
                  {runs.map((run) => {
                    const at = shownRuns.indexOf(run.op_id);
                    const style = at >= 0 ? RUN_STYLES[at] : null;
                    return (
                      <label key={run.op_id} className={`check pred-run ${style ? "on" : ""}`} title={runName(run)}>
                        <input type="checkbox" checked={Boolean(style)} onChange={(e) => pickRun(run.op_id, e.target.checked)} />
                        {style ? (
                          <span className="pred-key">
                            <svg width="22" height="10" aria-hidden>
                              <line x1="1" y1="5" x2="21" y2="5" stroke="currentColor" strokeWidth="2" strokeDasharray={style.dash} />
                            </svg>
                            <b>{style.letter}</b>
                          </span>
                        ) : (
                          <span className="pred-key" />
                        )}
                        <span>
                          {run.model ? `${run.model.name} v${run.model.version}` : "모델"}
                          <span className="muted small">
                            {" "}
                            · {run.kind === "eval" ? `평가${run.split ? `(${run.split})` : ""}` : `오토라벨${run.set?.name ? ` · ${run.set.name}` : ""}`} ·{" "}
                            {run.created_at.slice(0, 10)} · 예측 {(run.scores ?? []).filter((v) => v >= minScore).length}개
                          </span>
                        </span>
                      </label>
                    );
                  })}
                </div>
                <label className="pred-score">
                  <span className="small">
                    확신도 <strong>{Math.round(minScore * 100)}%</strong> 이상만
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={0.99}
                    step={0.01}
                    value={minScore}
                    onChange={(e) => pickScore(Number(e.target.value))}
                    aria-label="예측 확신도 하한"
                  />
                </label>
                {overlays.map(({ run, style }) => {
                  const missing = missingOf(run);
                  const off = [...drawnOff(run)].filter((i) => (run.scores?.[i] ?? 0) >= minScore).length;
                  return (
                    <div key={run.op_id} className="pred-run-detail">
                      <div className="small">
                        <b>{style.letter}</b> {runName(run, true)}
                      </div>
                      {run.kind === "eval" && (
                        <p className="muted small">
                          평가한 버전의 라벨과 맞은 것 {run.found ?? 0} · 물체가 없을 수 있는 라벨 {run.missed ?? 0} · 라벨이 없는 물체{" "}
                          {run.extra ?? 0} · 클래스 다름 {run.reclass ?? 0} · 박스 어긋남 {run.shifted ?? 0}
                        </p>
                      )}
                      {off > 0 && (
                        <p className="muted small">라벨이 있는 물체를 박스만 많이 다르게(또는 여럿을 하나로) 그린 예측 {off}개는 아래에 넣지 않았습니다.</p>
                      )}
                      {missing.length > 0 ? (
                        <>
                          <div className="muted small">지금 라벨에 없는 예측 {missing.length}개</div>
                          <div className="prediction-list" onMouseLeave={() => setHoverMissing(null)}>
                            {missing.map(({ label, score }, i) => (
                              <div
                                key={i}
                                className="prediction-row"
                                onMouseEnter={() =>
                                  label.length >= 5 && setHoverMissing({ box: label, tag: `${className(label[0])} ${Math.round(score * 100)}%` })
                                }
                                title="마우스를 올리면 이미지에서 이 예측의 자리를 노란 테두리로 보입니다"
                              >
                                <i style={{ borderColor: colorOf(label[0]) }} />
                                <span>
                                  {className(label[0])} · {Math.round(score * 100)}%
                                  {label.length >= 5 && (
                                    <span className="muted">
                                      {" "}
                                      · {placeOf(label[1], label[2])} · {Math.round(label[3] * w)}×{Math.round(label[4] * h)}
                                    </span>
                                  )}
                                </span>
                                {item.edit.allowed && (
                                  <button onClick={() => takePredictions([label])}>{task === "classify" ? "이 클래스로" : "라벨로 넣기"}</button>
                                )}
                              </div>
                            ))}
                          </div>
                          {missing.length > 1 && task !== "classify" && item.edit.allowed && (
                            <button className="small" onClick={() => takePredictions(missing.map((m) => m.label))}>
                              모두 라벨로 넣기
                            </button>
                          )}
                        </>
                      ) : (
                        <p className="muted small">{off > 0 ? "그 밖의" : "이 확신도 이상의"} 예측은 모두 지금 라벨에 있습니다.</p>
                      )}
                    </div>
                  );
                })}
              </>
            )}
          </section>
        )}

        <section>
          <div className="eyebrow">표시</div>
          {/* two even columns, each switch's key at its column's right edge */}
          <div className="view-toggles">
            <label className="check">
              <input type="checkbox" checked={showLabels || editing} disabled={editing} onChange={(e) => setShowLabels(e.target.checked)} />
              <span>라벨</span>
              <kbd>L</kbd>
            </label>
            <label className="check">
              <input type="checkbox" checked={showNames} onChange={(e) => setShowNames(e.target.checked)} />
              <span>클래스 이름</span>
              <kbd>N</kbd>
            </label>
            <label className="check">
              <input type="checkbox" checked={fill} onChange={(e) => setFill(e.target.checked)} />
              <span>박스 채우기</span>
              <kbd>F</kbd>
            </label>
            {shapes && hiddenNow.length > 0 && (
              <label className="check" title="학습할 때 회색으로 칠할 자리를 빗금으로 보입니다">
                <input type="checkbox" checked={showPlaces || editing} disabled={editing} onChange={(e) => setShowPlaces(e.target.checked)} />
                <span>가릴 곳</span>
                <kbd>H</kbd>
              </label>
            )}
            {anyFound && (
              <label className="check" title="검수가 걸린 라벨(또는 모델의 박스)에 두른 노란 테두리와 번호">
                <input type="checkbox" checked={showFlagged} onChange={(e) => setShowFlagged(e.target.checked)} />
                <span>검수 표시</span>
                <kbd>Q</kbd>
              </label>
            )}
          </div>
          {anyForeign && (
            <label className="check" title="다른 클래스 목록의 라벨에서, 이 버전에 같은 이름의 클래스가 없는 것은 숨깁니다">
              <input type="checkbox" checked={onlyHere} onChange={(e) => setOnlyHere(e.target.checked)} /> 이 버전의 클래스만
            </label>
          )}
          <div className="class-chips">
            {counts.map(([name, { n, id }]) => (
              <button key={name} className={`class-chip ${hidden.has(name) ? "off" : ""}`} onClick={() => toggleClass(name)} aria-pressed={!hidden.has(name)}>
                <i style={{ background: shownRevision ? colorIn(shownRevision, id) : colorOf(id) }} />
                {name} <span>{n}</span>
              </button>
            ))}
          </div>
          {counts.length > 1 && (
            <div className="row-actions">
              <button onClick={() => setHidden(new Set())}>모두</button>
              <button onClick={() => setHidden(new Set(counts.map(([name]) => name)))}>없음</button>
            </div>
          )}
        </section>

        {item && shownRevision && task !== "classify" && shownRevision.boxes.length > 0 && (
          <LabelList
            revision={shownRevision}
            order={counts.map(([name]) => name)}
            width={w}
            height={h}
            colorIn={colorIn}
            classHidden={(name) => hidden.has(name)}
            off={(i) => boxOff(shownRevision, i)}
            active={hoverBox ?? focusBox}
            picked={editing ? selected : focusBox}
            editing={editing}
            offers={offers}
            canBack={(o) => oldBox(o) !== null}
            onBox={toggleBox}
            onAllBoxes={() => takeModelBoxes(inOneGo)}
            all={inOneGo.length}
            onHover={setHoverBox}
            onPick={(i) => (editing ? select(i) : setFocusBox(focusBox === i ? null : i))}
            flagged={
              anyFound
                ? new Map(
                    numbered
                      .flatMap((g) => [...g.labels, ...g.pairs.filter((p) => p.open)].map((l) => [shownAt(l.i), l.n] as [number, number]))
                      .filter(([at]) => at >= 0)
                      .reverse(), // a label more than one check found keeps its first number
                  )
                : undefined
            }
            onToggle={(i) => {
              const key = `${shownRevision.id}:${i}`;
              const next = new Set(hiddenBoxes);
              if (next.has(key)) next.delete(key);
              else next.add(key);
              setHiddenBoxes(next);
              if (focusBox === i) setFocusBox(null);
            }}
            onShowAll={() => setHiddenBoxes(new Set())}
          />
        )}

        {item && (
          <>
            <section>
              <div className="eyebrow">버전별 라벨</div>
              {item.revisions.map((r) => (
                <div key={r.id} className={`revision ${r.id === revisionId ? "active" : ""} ${r.id === compare?.id ? "paired" : ""}`}>
                  <input
                    type="radio"
                    name="revision"
                    checked={r.id === revisionId}
                    disabled={editing}
                    onChange={() => setRevisionId(r.id)}
                    aria-label={`${revisionName(r)} 라벨 보기`}
                  />
                  <div className="revision-body" onClick={() => !editing && setRevisionId(r.id)}>
                    <div>
                      <strong title={`라벨 개정 ${r.rev}`}>{revisionName(r)}</strong> ·{r.state === "labelled" ? `박스 ${r.box_count}개` : STATE_LABEL[r.state]}
                      {(r.hidden?.length ?? 0) > 0 && ` · 가릴 곳 ${r.hidden.length}개`} · 클래스 {r.label_space.classes}개
                      {r.id === item.revision_id && <span className="tag accent">이 버전</span>}
                    </div>
                    <div className="muted small">
                      {sourceLabel(r.source)}
                      {r.origin ? ` · 출처 ${r.origin}` : ""} · {r.created_at.slice(0, 10)}
                    </div>
                    {r.id === revisionId && r.labelled_classes.length > 0 && (
                      <div className="muted small">
                        이 이미지에서 찾아본 클래스 {r.labelled_classes.length}개: {r.labelled_classes.slice(0, 12).join(", ")}
                        {r.labelled_classes.length > 12 && " 외"} (라벨이 없는 클래스는 이미지에 없다고 배움)
                      </div>
                    )}
                  </div>
                  {!editing && item.revisions.length > 1 && r.id !== revisionId && (
                    <button
                      className={`icon-btn pair-btn ${r.id === compare?.id ? "active" : ""}`}
                      onClick={() => setCompareId(r.id === compare?.id ? null : r.id)}
                      title={r.id === compare?.id ? "나란히 보기 닫기" : "선택한 라벨과 나란히 보기"}
                      aria-pressed={r.id === compare?.id}
                    >
                      <Icon name="columns" size={14} />
                    </button>
                  )}
                </div>
              ))}
              {!editing && item.revisions.length > 1 && !compare && <p className="muted small">옆의 버튼으로 두 라벨을 나란히 볼 수 있습니다.</p>}
            </section>

            <section>
              <div className="eyebrow">이미지</div>
              <dl className="info">
                <dt>크기</dt>
                <dd>
                  {item.width}×{item.height} · {bytesLabel(item.bytes)}
                </dd>
                <dt>사이트</dt>
                <dd>{item.site || "–"}</dd>
                <dt>{item.frame_at ? "영상" : "카메라"}</dt>
                <dd>{item.frame_at ? `${item.camera} · ${item.frame_at}` : item.camera || "–"}</dd>
                {item.taken_at && (
                  <>
                    <dt>찍은 때</dt>
                    <dd>{item.taken_at}</dd>
                  </>
                )}
                <dt>split</dt>
                <dd>{SPLIT_LABEL[item.split] ?? item.split}</dd>
                <dt>sha256</dt>
                <dd className="mono" title={item.sha256}>
                  {item.sha256.slice(0, 16)}…
                </dd>
                <dt>경로</dt>
                <dd className="mono path">{item.rel_path}</dd>
              </dl>
            </section>

            <section>
              <div className="eyebrow">포함된 버전 ({item.releases.length})</div>
              <ul className="release-list">
                {item.releases.map((r) => (
                  <li key={r.id}>
                    <a href={`#/datasets/${r.id}`} className={r.current ? "current" : ""} onClick={closeIfHere}>
                      {r.dataset} {r.version}
                    </a>
                    <span className="muted small">
                      {SPLIT_LABEL[r.split] ?? r.split}
                      {r.rev !== currentRev && " · 라벨이 다름"}
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          </>
        )}
      </aside>
    </div>
  );
}

/** Where a label sits in the image, in words: 왼쪽 위, 가운데, 오른쪽 아래 … */
function placeOf(cx: number, cy: number): string {
  const col = cx < 1 / 3 ? "왼쪽" : cx < 2 / 3 ? "가운데" : "오른쪽";
  const row = cy < 1 / 3 ? "위" : cy < 2 / 3 ? "가운데" : "아래";
  if (col === "가운데") return row === "가운데" ? "가운데" : `가운데 ${row}`;
  return row === "가운데" ? col : `${col} ${row}`;
}

/** Every label of the labels shown, one row each, in words: its class and its number within the class (top to
 * bottom, left to right), where it is and how big. Pointing at a row makes its label blink on the image; a row turns
 * its label off on its own (while viewing) or picks it (while fixing). */
/** What the button of a label with a model's box says. */
const boxWords = (o: Offer, back: boolean) => (!hasIt(o) ? "모델 박스로" : back ? "원래 박스로" : "모델 박스와 같음");

function LabelList({
  offers,
  canBack,
  onBox,
  onAllBoxes,
  all,
  revision,
  order,
  width,
  height,
  colorIn,
  classHidden,
  off,
  active,
  picked,
  editing,
  onHover,
  onPick,
  onToggle,
  onShowAll,
  flagged,
}: {
  offers: Map<number, Offer>; // the models' boxes for these labels
  canBack: (o: Offer) => boolean;
  onBox: (index: number) => void; // take the model's box, or the old one back
  onAllBoxes: () => void;
  all: number; // how many that takes together
  revision: Revision;
  order: string[]; // classes as the chips list them
  width: number;
  height: number;
  colorIn: (r: Revision, cls: number) => string;
  classHidden: (name: string) => boolean;
  off: (index: number) => boolean;
  active: number | null;
  picked: number | null;
  editing: boolean;
  onHover: (index: number | null) => void;
  onPick: (index: number) => void;
  onToggle: (index: number) => void;
  onShowAll: () => void;
  flagged?: Map<number, number>; // the labels 검수 flagged, by their number in its list (this version's labels)
}) {
  const names = Object.fromEntries(revision.classes.map((c) => [c.id, c.name])) as Record<number, string>;
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // a label picked elsewhere (a 검수 row, the image): its row comes into view within the list. The panel around the
    // list stays where it is, so whoever goes down 검수's rows keeps their place (``scrollIntoView`` moves both).
    const box = list.current;
    const row = picked == null ? null : box?.querySelector<HTMLElement>(`[data-label="${picked}"]`);
    if (!box || !row) return;
    const [top, bottom] = [row.getBoundingClientRect().top, row.getBoundingClientRect().bottom];
    const seen = box.getBoundingClientRect();
    if (top < seen.top) box.scrollTop -= seen.top - top;
    else if (bottom > seen.bottom) box.scrollTop += bottom - seen.bottom;
  }, [picked]);
  const rows = revision.boxes
    .map((b, i) => ({ b, i, name: isPlace(b) ? PLACE_NAME : (names[b[0]] ?? String(b[0])) }))
    .filter(({ b }) => b.length >= 5)
    .sort((a, z) => order.indexOf(a.name) - order.indexOf(z.name) || a.b[2] - z.b[2] || a.b[1] - z.b[1]);
  const seen = new Map<string, number>();
  const numbered = rows.map((row) => {
    const n = (seen.get(row.name) ?? 0) + 1;
    seen.set(row.name, n);
    return { ...row, n };
  });
  const turnedOff = rows.filter(({ i }) => off(i)).length;
  return (
    <section className="label-list-panel">
      <div className="label-list-head">
        <div className="eyebrow">
          라벨 {rows.filter(({ b }) => !isPlace(b)).length}개
          {rows.some(({ b }) => isPlace(b)) && ` · 가릴 곳 ${rows.filter(({ b }) => isPlace(b)).length}개`}
        </div>
        {!editing && turnedOff > 0 && (
          <button className="link small" onClick={onShowAll}>
            끈 {turnedOff}개 다시 보이기
          </button>
        )}
      </div>
      {all > 0 && (
        <button
          className="small box-all"
          onClick={onAllBoxes}
          title="라벨마다 같은 물체에 모델이 그린 박스를 씁니다. 클래스는 그대로입니다. 눈으로 끈 라벨과, 모델 박스가 옆 물체까지 덮은 라벨은 바꾸지 않습니다"
        >
          이 이미지 모두 모델 박스로 <span className="muted num">{all}</span>
        </button>
      )}
      <div className="label-list" ref={list} onMouseLeave={() => onHover(null)}>
        {numbered.map(({ b, i, name, n }) => {
          const [, cx, cy, bw, bh] = b;
          const classOff = classHidden(name);
          const isOff = classOff || off(i);
          const color = colorIn(revision, b[0]);
          const offer = offers.get(i);
          return (
            <div
              key={i}
              data-label={i}
              className={`label-row ${isOff ? "off" : ""} ${active === i ? "lit" : ""} ${picked === i ? "picked" : ""}`}
              onMouseEnter={() => onHover(i)}
            >
              <button className="label-pick" onClick={() => onPick(i)} title={editing ? "이 라벨 고르기" : "이 라벨을 계속 깜박이게 (다시 누르면 풀기)"}>
                <i style={{ background: color }} />
                <span className="label-name">
                  {name} <span className="muted">{n}</span>
                  {flagged?.has(i) && (
                    <span className="label-qa" title={`검수가 걸린 라벨: 위 검수 목록의 ${flagged.get(i)}번`}>
                      검수 {flagged.get(i)}
                    </span>
                  )}
                  {offer && hasIt(offer) && canBack(offer) && <span className="label-qa label-box">모델 박스</span>}
                </span>
                <span className="muted small label-where">
                  {placeOf(cx, cy)} · {Math.round(bw * width)}×{Math.round(bh * height)}
                </span>
              </button>
              {!editing && (
                <button
                  className="icon-btn label-eye"
                  onClick={() => onToggle(i)}
                  disabled={classOff}
                  aria-pressed={!isOff}
                  title={classOff ? "클래스가 꺼져 있습니다 (위의 클래스 칩)" : isOff ? "이 라벨 보이기" : "이 라벨만 끄기"}
                  aria-label={`${name} ${n} ${isOff ? "보이기" : "끄기"}`}
                >
                  <Icon name={isOff ? "eye-off" : "eye"} size={15} />
                </button>
              )}
              {offer && picked === i && (
                <div className="box-row small">
                  <button className="small" onClick={() => onBox(i)} disabled={hasIt(offer) && !canBack(offer)}>
                    {boxWords(offer, canBack(offer))} <kbd>M</kbd>
                  </button>
                  <span className="muted ellipsis" title={offer.who}>
                    {offer.who}
                    {!hasIt(offer) && ` · 겹침 ${offer.over.toFixed(2)}`}
                    {offer.covers && !hasIt(offer) && " · 옆 물체까지 덮음"}
                  </span>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}
