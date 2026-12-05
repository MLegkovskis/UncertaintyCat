import { useQuery } from "@tanstack/react-query";
import type { MouseEvent } from "react";
import { Navigate } from "react-router-dom";

import { api } from "../api";
import { useCloudflareSignIn } from "../auth-client";
import landingMarkup from "../landing.html?raw";

export function Home() {
  const session = useQuery({ queryKey: ["session-policy"], queryFn: api.session });
  const { beginSignIn, isSigningIn, signInError } = useCloudflareSignIn();
  if (session.data?.identity.authenticated) return <Navigate to="/studies" replace />;

  function signIn(event: MouseEvent<HTMLDivElement>) {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey ||
        !(event.target instanceof Element) || !event.target.closest("[data-open-workspace]")) return;
    event.preventDefault();
    if (!isSigningIn) void beginSignIn(`${window.location.origin}/studies`);
  }

  return (
    <main className="page home-page">
      {/* Build-owned static markup is also served directly to crawlers. */}
      <div onClick={signIn} dangerouslySetInnerHTML={{ __html: landingMarkup }} />
      {isSigningIn && <p className="landing-auth-status" role="status">Connecting to Cloudflare…</p>}
      {signInError && <p className="landing-auth-status error-copy" role="alert">{signInError}</p>}
    </main>
  );
}
