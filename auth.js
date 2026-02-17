// ============================================================
// auth.js — Shared Firebase Auth + Firestore helpers
// Import this in login.html, register.html, dashboard, etc.
// ============================================================

import { initializeApp } from "https://www.gstatic.com/firebasejs/10.12.2/firebase-app.js";
import {
  getAuth,
  createUserWithEmailAndPassword,
  signInWithEmailAndPassword,
  signOut,
  onAuthStateChanged
} from "https://www.gstatic.com/firebasejs/10.12.2/firebase-auth.js";
import {
  getFirestore,
  doc,
  setDoc,
  getDoc,
  serverTimestamp
} from "https://www.gstatic.com/firebasejs/10.12.2/firebase-firestore.js";

// ─── 🔧 YOUR FIREBASE CONFIG ────────────────────────────────
export const firebaseConfig = {
  apiKey: "AIzaSyCIfUlp3iyHWZysApU6OfSI1LQoE8gK1EQ",
  authDomain: "neural-breach-hackathon.firebaseapp.com",
  projectId: "neural-breach-hackathon",
  storageBucket: "neural-breach-hackathon.firebasestorage.app",
  messagingSenderId: "1046109902010",
  appId: "1:1046109902010:web:dbffd27a203bcad1ff9e83"
};
// ────────────────────────────────────────────────────────────

const app  = initializeApp(firebaseConfig);
export const auth = getAuth(app);
export const db   = getFirestore(app);

// ── Register new user ────────────────────────────────────────
// Saves to Firestore using the schema: { uid, name, email, college, avatarUrl }
export async function registerUser(email, password, college, displayName) {
  const cred = await createUserWithEmailAndPassword(auth, email, password);
  const user = cred.user;

  // avatarUrl: capture Firebase Auth photoURL if OAuth provider supplied one
  const avatarUrl = user.photoURL || "";

  console.log("[Auth] Registering user:", user.uid);
  console.log("[Auth] photoURL from Auth provider:", avatarUrl || "(none)");

  // Save profile — uses "name" field to match current Firestore schema
  await setDoc(doc(db, "users", user.uid), {
    uid:          user.uid,
    name:         displayName || user.displayName || email.split("@")[0],
    displayName:  displayName || user.displayName || email.split("@")[0], // backwards compat
    email,
    college:      college || "",
    avatarUrl,          // empty string if no photo; settable later via profile page
    points:       0,
    uploadsCount: 0,
    createdAt:    serverTimestamp()
  });

  console.log("[Auth] User profile saved to Firestore");
  return user;
}

// ── Login ────────────────────────────────────────────────────
export async function loginUser(email, password) {
  const cred = await signInWithEmailAndPassword(auth, email, password);
  console.log("[Auth] Logged in:", cred.user.uid);
  return cred.user;
}

// ── Logout ───────────────────────────────────────────────────
export async function logoutUser() {
  await signOut(auth);
  window.location.href = "login.html";
}

// ── Get user profile from Firestore ──────────────────────────
// Returns merged object: Firestore data + Auth photoURL fallback for avatar
export async function getUserProfile(uid) {
  console.log("[Auth] Fetching profile for uid:", uid);

  const snap = await getDoc(doc(db, "users", uid));

  if (!snap.exists()) {
    console.warn("[Auth] No Firestore profile found for uid:", uid);
    return null;
  }

  const data = snap.data();

  // Resolve avatar priority chain:
  // 1. Firestore avatarUrl  2. Auth photoURL  3. empty → initials in UI
  const currentUser  = auth.currentUser;
  const authPhotoURL = currentUser?.photoURL || "";

  if (!data.avatarUrl && authPhotoURL) {
    console.log("[Auth] avatarUrl missing in Firestore — using Auth photoURL:", authPhotoURL);
    data.avatarUrl = authPhotoURL;
  }

  // Normalise name field: support both "name" (current) and legacy "displayName"
  data.name = data.name || data.displayName || data.email || "";

  console.log("[Auth] Profile resolved:", {
    name:      data.name,
    college:   data.college,
    avatarUrl: data.avatarUrl || "(none — UI will show initials)",
    points:    data.points ?? 0
  });

  return data;
}

// ── Auth guard: redirect to login if not signed in ───────────
export function requireAuth(callback) {
  return new Promise(resolve => {
    onAuthStateChanged(auth, user => {
      if (!user) {
        console.log("[Auth] Not signed in — redirecting to login.html");
        window.location.href = "login.html";
        return;
      }
      resolve(user);
      if (callback) callback(user);
    });
  });
}

// ── Auth redirect: if already signed in, go to index ─────────
export function redirectIfLoggedIn() {
  onAuthStateChanged(auth, user => {
    if (user) {
      console.log("[Auth] Already signed in as", user.uid, "— redirecting to index.html");
      window.location.href = "index.html";
    }
  });
}