import { useQuery } from "@tanstack/react-query";
import { Cloud, ShieldCheck } from "lucide-react";
import type { PropsWithChildren } from "react";

import { api } from "../api";
import { useCloudflareSignIn } from "../auth-client";

export function AuthenticatedRoute({ children }: PropsWithChildren) {
  const session = useQuery({ queryKey: ["session-policy"], queryFn: api.session });
  const { beginSignIn, isSigningIn, signInError } = useCloudflareSignIn();

  if (session.isPending) {
    return <div className="route-loading" role="status">Checking your secure session…</div>;
  }

  if (session.data?.identity.authenticated) {
    return children;
  }
  const signInAvailable = session.data?.providers.includes("cloudflare");

  return (
    <div className="page auth-required-page">
      <section className="auth-required-card">
        <span className="catalog-icon"><ShieldCheck /></span>
        <span className="section-kicker">Authentication required</span>
        <h1>Sign in before starting an analysis.</h1>
        <p>
          Models, datasets, executions, reports, shared evidence, and AI
          conversations are private to an authenticated UncertaintyCat account.
        </p>
        {signInAvailable ? (
          <button
            className="button primary"
            type="button"
            onClick={() => void beginSignIn(window.location.href)}
            disabled={isSigningIn}
          >
            <Cloud /> {isSigningIn ? "Connecting to Cloudflare…" : "Continue with Cloudflare"}
          </button>
        ) : (
          <div>
            <p className="error-copy" role="alert">Sign-in is temporarily unavailable. Please try again shortly.</p>
            <button className="button secondary" type="button" disabled={session.isFetching} onClick={() => void session.refetch()}>
              {session.isFetching ? "Checking session…" : "Retry session check"}
            </button>
          </div>
        )}
        {signInError && <p className="error-copy" role="alert">{signInError}</p>}
      </section>
    </div>
  );
}
