import { readFile } from "fs/promises";
import { request } from "http";
import { join } from "path";
import local from "../../local_service.json";

class ApiError extends Error {
	constructor(message: string, readonly kind: "connection" | "timeout" | "auth" | "response") {
		super(message);
	}
}

const JOB_TEXT_FIELDS = ["job_id", "source_path", "message", "output_path", "error", "created_at", "finished_at"] as const;

export type Job = Record<(typeof JOB_TEXT_FIELDS)[number], string> & {
	status: string;
	overall_progress: number;
	step: number;
	retryable: boolean;
};

interface ServiceState {
	active: Job | null;
	recent: Job[];
	steps: string[];
}

export type PanelSnapshot =
	| { kind: "live"; state: ServiceState }
	| { kind: "offline"; recent: Job[]; problem: string };

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isJob(value: unknown): value is Job {
	return isRecord(value)
		&& JOB_TEXT_FIELDS.every(key => typeof value[key] === "string") && typeof value.status === "string"
		&& typeof value.overall_progress === "number" && Number.isFinite(value.overall_progress)
		&& typeof value.step === "number" && typeof value.retryable === "boolean";
}

function isState(value: unknown): value is ServiceState {
	return isRecord(value) && (value.active === null || isJob(value.active))
		&& Array.isArray(value.recent) && value.recent.every(isJob)
		&& Array.isArray(value.steps) && value.steps.every(step => typeof step === "string");
}

export const APP_DATA_DIR = join(process.env.LOCALAPPDATA ?? "", local.dataDirectory);

async function readPublished(name: keyof typeof local.files): Promise<string> {
	try {
		return (await readFile(join(APP_DATA_DIR, local.files[name]), "utf8")).trim();
	} catch {
		return "";
	}
}

/** The recent jobs the tray last published, readable after it has exited. */
async function readHistory(): Promise<Job[]> {
	try {
		const jobs: unknown = JSON.parse(await readPublished("history"));
		return Array.isArray(jobs) ? jobs.filter(isJob) : [];
	} catch {
		return [];
	}
}

export class TranscriberApi {
	private starting: Promise<void> | null = null;

	constructor(private readonly launchTray: () => Promise<void>) {}

	async panelSnapshot(): Promise<PanelSnapshot> {
		try {
			return { kind: "live", state: await this.state() };
		} catch (error) {
			const problem = error instanceof ApiError && error.kind === "connection" ? "" :
				error instanceof Error ? error.message : String(error);
			return { kind: "offline", recent: await readHistory(), problem };
		}
	}

	private async withTray<T>(action: () => Promise<T>): Promise<T> {
		try {
			return await action();
		} catch (error) {
			if (!(error instanceof ApiError && error.kind === "connection")) throw error;
		}
		this.starting ??= this.startTray().finally(() => { this.starting = null; });
		await this.starting;
		return action();
	}

	private async startTray() {
		await this.launchTray();
		const deadline = Date.now() + local.startTimeoutSeconds * 1000;
		while (Date.now() < deadline) {
			await new Promise(resolve => setTimeout(resolve, 1000));
			try {
				await this.state();
				return;
			} catch {
				// The tray can publish the port or secret before its HTTP server is ready.
			}
		}
		throw new Error("转录服务启动超时");
	}

	private async call(method: "GET" | "POST", route: string, body?: unknown): Promise<unknown> {
		const [secret, recordedPort] = await Promise.all([readPublished("token"), readPublished("port")]);
		const port = Number(recordedPort);
		if (!Number.isInteger(port) || port < 1 || port > 65535) throw new ApiError("转录服务还没有启动过", "connection");
		const data = body === undefined ? undefined : JSON.stringify(body);
		const response = await new Promise<{ status: number; text: string }>((resolve, reject) => {
			const req = request({ hostname: local.address, port, path: route, method,
				headers: { Authorization: `Bearer ${secret}`, "Content-Type": "application/json",
					...(data === undefined ? {} : { "Content-Length": Buffer.byteLength(data) }) },
			}, res => {
				const chunks: string[] = [];
				res.setEncoding("utf8");
				res.on("data", (chunk: string) => chunks.push(chunk));
				res.on("error", error => reject(new ApiError(error.message, "response")));
				res.on("end", () => resolve({ status: res.statusCode ?? 0, text: chunks.join("") }));
			});
			const timer = setTimeout(() => req.destroy(new ApiError("请求超时，请稍后刷新确认操作结果", "timeout")), local.requestTimeoutSeconds * 1000);
			req.on("close", () => clearTimeout(timer));
			req.on("error", error => {
				if (error instanceof ApiError) return reject(error);
				// Only a refused connection proves the tray never received the action.
				const kind = "code" in error && error.code === "ECONNREFUSED" ? "connection" : "response";
				reject(new ApiError(error.message, kind));
			});
			req.end(data);
		});
		let payload: unknown;
		try {
			payload = JSON.parse(response.text);
		} catch {
			throw new ApiError(`HTTP ${response.status}：服务返回了非 JSON 内容`, "response");
		}
		if (response.status !== 200) {
			throw new ApiError(response.status === 401 ? "服务鉴权失败，请检查本机 API 密钥" :
				isRecord(payload) && typeof payload.error === "string" ? payload.error : `HTTP ${response.status}`,
				response.status === 401 ? "auth" : "response");
		}
		return payload;
	}

	private async state(): Promise<ServiceState> {
		const state = await this.call("GET", local.routes.state);
		if (!isState(state)) throw new Error("转录服务返回了无效的任务状态");
		return state;
	}
	queue(paths: string[]): Promise<string[]> {
		return this.submit(local.routes.jobs, { paths });
	}

	retry(jobId: string): Promise<string[]> {
		return this.submit(`${local.routes.jobs}/${encodeURIComponent(jobId)}/retry`, {});
	}

	private async submit(route: string, body: object): Promise<string[]> {
		const result = await this.withTray(() => this.call("POST", route, body));
		if (!isRecord(result) || !Array.isArray(result.queued) || !result.queued.every(id => typeof id === "string")) {
			throw new Error("转录服务返回了无效的排队结果");
		}
		return result.queued;
	}

	cancel = () => this.call("POST", local.routes.cancel, {});
	setToken = (token: string) => this.withTray(() => this.call("POST", local.routes.token, { token }));

	async clearCache(): Promise<{ deleted_count: number; reclaimed_bytes: number }> {
		const result = await this.withTray(() => this.call("POST", local.routes.clearCache, {}));
		if (!isRecord(result) || typeof result.deleted_count !== "number" || typeof result.reclaimed_bytes !== "number") {
			throw new Error("转录服务返回了无效的清理结果");
		}
		return { deleted_count: result.deleted_count, reclaimed_bytes: result.reclaimed_bytes };
	}
}
