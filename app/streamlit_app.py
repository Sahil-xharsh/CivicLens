"""Streamlit text demo for the local CivicLens API."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import requests
import streamlit as st


st.set_page_config(page_title="CivicLens", page_icon="🏙️")
st.title("CivicLens complaint triage")
st.caption("Research demo. A human must review urgent or uncertain cases.")

complaint = st.text_area(
    "Describe the civic issue",
    max_chars=5000,
    height=160,
    placeholder="Example: A fallen cable is across the footpath near the bus stop.",
)

if st.button("Classify complaint", type="primary", disabled=not complaint.strip()):
    request = Request(
        "http://127.0.0.1:8000/classify",
        data=json.dumps({"text": complaint}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        st.error(f"The API rejected the request ({error.code}).")
    except (URLError, TimeoutError) as error:
        st.error(f"Could not reach the local API: {error}")
    else:
        prediction = result["prediction"]
        policy = result["policy"]
        st.subheader("Model estimate")
        first, second, third = st.columns(3)
        first.metric("Category", prediction["category"])
        second.metric("Urgency", prediction["urgency"])
        third.metric("Emergency risk", "Flagged" if prediction["is_emergency"] else "Not flagged")
        st.write(f"Emergency score: {prediction['emergency_probability']:.2f}")
        st.write(f"Category confidence: {prediction['confidence']:.2f}")

        st.subheader("Policy suggestion")
        if policy["action"] == "human_review":
            st.warning("Send for human review: " + ", ".join(policy["reasons"]))
        else:
            st.info(f"Suggested category route: {policy['suggested_route']}")
        st.caption(result["notice"])

st.divider()
st.subheader("Or upload a photo")
st.caption("The caption is an AI-generated description and may miss or invent details.")
photo = st.file_uploader(
    "Choose a JPEG, PNG, or WebP image (up to 8 MB)",
    type=["jpg", "jpeg", "png", "webp"],
    max_upload_size=8,
)

if photo is not None:
    st.image(photo, caption=photo.name, use_container_width=True)
    if st.button("Caption and classify photo", type="primary"):
        try:
            response = requests.post(
                "http://127.0.0.1:8000/classify-image",
                files={"file": (photo.name, photo.getvalue(), photo.type)},
                timeout=180,
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as error:
            st.error(f"Photo request failed: {error}")
        else:
            prediction = result["prediction"]
            policy = result["policy"]
            st.write("**Generated caption:** " + result["caption"])
            first, second, third = st.columns(3)
            first.metric("Category", prediction["category"])
            second.metric("Urgency", prediction["urgency"])
            third.metric("Emergency risk", "Flagged" if prediction["is_emergency"] else "Not flagged")
            st.write(f"Emergency score: {prediction['emergency_probability']:.2f}")
            st.write(f"Category confidence: {prediction['confidence']:.2f}")
            if policy["action"] == "human_review":
                st.warning("Send for human review: " + ", ".join(policy["reasons"]))
            else:
                st.info(f"Suggested category route: {policy['suggested_route']}")
            st.caption(result["notice"])
