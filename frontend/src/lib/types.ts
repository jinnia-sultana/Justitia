export type Role = "admin" | "senior" | "junior" | "clerk";

export interface Me {
  id: string;
  email: string;
  name: string;
  role: Role;
  must_reenroll_2fa: boolean;
}

export interface TwoFactor {
  secret: string;
  qr: string;
  recovery_key: string;
  setup_token: string;
}

export interface CaseRow {
  case_id: string;
  name: string;
  status: "open" | "closed";
  court: string | null;
  access: "owner" | "edit" | "upload_only";
  owner_name: string | null;
  documents: number;
  documents_done: number;
  documents_failed: number;
  documents_need_review: number;
}

export interface AdminCase {
  case_id: string;
  name: string;
  status: "open" | "closed";
  owner_user_id: string | null;
  members: { user_id: string; name: string; role: Role; status: string; access: string }[];
}

export interface User {
  id: string;
  email: string;
  name: string;
  role: Role;
  status: "active" | "deactivated";
  must_reenroll_2fa: boolean;
  locked_until: string | null;
}

export interface Invitation {
  id: string;
  email: string;
  role: Role;
  case_ids: string[];
  expiry_hours: number;
  expires_at: string;
  created_at: string;
  emailed_at: string | null;
  email_error: string | null;
  status: "pending" | "accepted" | "revoked" | "expired";
}

export interface Notification {
  id: number;
  kind: string;
  case_id: string | null;
  case_name: string | null;
  read_at: string | null;
  created_at: string;
}

export interface Notifications {
  items: Notification[];
  unread: number;
}

export interface UsageTotals {
  tasks: number;
  tokens: number;
  cost_usd: number;
  avg_latency_ms: number;
  stop_reasons: Record<string, number>;
}

export interface AuditEntry {
  id: number;
  at: string;
  actor_id: string | null;
  actor_name: string | null;
  action: string;
  target_name: string | null;
  case_id: string | null;
  case_name: string | null;
  ip: string | null;
  result: string;
}

export interface CaseDocument {
  doc_id: string;
  filename: string;
  doc_type: string;
  status: "queued" | "processing" | "needs_review" | "done" | "failed";
  problem: string | null;
  page_count: number;
  local_only: boolean;
  created_at: string;
}

interface DocumentRow {
  doc_id: string;
  filename: string;
  case_id: string;
  case_name: string;
}

export interface Panels {
  my_cases: { cases: CaseRow[] | AdminCase[]; can_create: boolean };
  notifications: Notifications;
  ocr_review?: { documents: (DocumentRow & { pages: number[] })[] };
  processing?: { documents: (DocumentRow & { status: string })[] };
  research?: {
    tasks: {
      task_id: string;
      case_id: string;
      case_name: string;
      status: string;
      current_step: string | null;
      steps_used: number;
      tokens: number;
      stop_reason: string | null;
      created_at: string;
    }[];
  };
  arguments?: { available: boolean; can_decide: boolean };
  users?: { counts: { active: number; deactivated: number; locked: number }; locked: User[]; pending: Invitation[] };
  security?: { entries: AuditEntry[] };
  usage?: UsageTotals;
  installation?: {
    library: { provisions: number; judgments: number; updated_at: string | null };
    backup: {
      newest: { status: "queued" | "running" | "finished" | "failed"; error: string | null; created_at: string } | null;
      last_finished: { finished_at: string; file_name: string; size_bytes: number } | null;
    };
  };
}
