// Made for characters of Humanoid Maker. One shader for the Universal and the Built-in pipeline.
Shader "Humanoid Maker/Eye"
{
    Properties
    {
        [MainTexture] _BaseMap("Colour", 2D) = "white" {}
        [MainColor] _BaseColor("Tint", Color) = (1, 1, 1, 1)
        [Normal] _BumpMap("Normal", 2D) = "bump" {}
        _BumpScale("Normal strength", Range(0, 2)) = 1
        _MaskMap("Mask (metal, occlusion, -, smoothness)", 2D) = "white" {}
        _Smoothness("Smoothness", Range(0, 1)) = 1
        _Occlusion("Occlusion", Range(0, 1)) = 1
        _EmissionMap("Light of its own", 2D) = "black" {}
        [HDR] _EmissionColor("Its colour", Color) = (0, 0, 0, 1)
        [Header(The iris lies behind a clear dome)] _Iris("Size of the iris in the picture", Range(0.05, 0.5)) = 0.25
        _Dome("Height of the dome", Range(0, 1)) = 0.42
        _Depth("Light that reaches the iris", Range(0, 1)) = 0.68
        _Gather("Light from one side brightens the other", Range(0, 2)) = 0.9
        [HideInInspector] _Cutoff("Alpha cutoff", Range(0, 1)) = 0
        [HideInInspector] _Cull("Cull", Float) = 2
    }
    SubShader
    {
        PackageRequirements { "com.unity.render-pipelines.universal" }
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Opaque" "Queue" = "Geometry" }
        Pass
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForward" }
            Cull [_Cull]
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmFrag
            #define HM_EYE
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile_fragment _ _SHADOWS_SOFT
            #pragma multi_compile_fragment _ _SCREEN_SPACE_OCCLUSION
            #pragma multi_compile _ _FORWARD_PLUS _CLUSTER_LIGHT_LOOP
            #pragma multi_compile_fog
            #pragma multi_compile_instancing
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #include "HmURP.hlsl"
            ENDHLSL
        }
        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode" = "ShadowCaster" }
            ZWrite On
            Cull [_Cull]
            ColorMask 0
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmShadowVert
            #pragma fragment HmDepthFrag
            #define HM_EYE
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #pragma multi_compile_instancing
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #include "HmURP.hlsl"
            ENDHLSL
        }
        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode" = "DepthOnly" }
            ZWrite On
            Cull [_Cull]
            ColorMask R
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmDepthFrag
            #define HM_EYE
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #pragma multi_compile_instancing
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #include "HmURP.hlsl"
            ENDHLSL
        }
        Pass
        {
            Name "DepthNormals"
            Tags { "LightMode" = "DepthNormals" }
            ZWrite On
            Cull [_Cull]
            ZTest LEqual
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmNormalFrag
            #define HM_EYE
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #pragma multi_compile_instancing
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #include "HmURP.hlsl"
            ENDHLSL
        }
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" }
        Pass
        {
            Tags { "LightMode" = "ForwardBase" }
            Cull [_Cull]
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmFrag
            #define HM_EYE
            #pragma multi_compile_fwdbase
            #pragma multi_compile_fog
            #include "HmBuiltin.hlsl"
            ENDHLSL
        }
        Pass
        {
            Tags { "LightMode" = "ForwardAdd" }
            Cull [_Cull]
            Blend One One
            ZWrite Off
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmFrag
            #define HM_EYE
            #pragma multi_compile_fwdadd_fullshadows
            #pragma multi_compile_fog
            #include "HmBuiltin.hlsl"
            ENDHLSL
        }
        Pass
        {
            Tags { "LightMode" = "ShadowCaster" }
            Cull [_Cull]
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmShadowVert
            #pragma fragment HmShadowFrag
            #define HM_EYE
            #pragma multi_compile_shadowcaster
            #include "HmBuiltin.hlsl"
            ENDHLSL
        }
    }
}
